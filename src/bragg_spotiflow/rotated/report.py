"""One Markdown report with its tables and figures, written from the saved results only.

.. code-block:: python

    write_report(s, results)["file"]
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
from bragg_spotiflow.rotated import figures as G
from bragg_spotiflow.rotated.decide import BASE, CONTRASTS, FCUNET
from bragg_spotiflow.rotated.scorecard import paths
from bragg_spotiflow.rotated.settings import FITTED, KINDS, SHARED, Study, finished, receipt, write_receipt
from bragg_spotiflow.round4.froc import FP, TP
from bragg_spotiflow.round7.settings import fit_name

READING = {"useful gain": "a demonstrated useful gain", "trade-off": "a gain that breaks a guardrail",
           "smaller gain": "a demonstrated gain, but smaller than the useful size", "worse": "a demonstrated loss",
           "useful gain excluded": "a useful gain is excluded", "uncertain": "insufficient evidence either way",
           "unresolved": "no supported answer"}


def pct(v: float | None, digits: int = 1) -> str:
    """A fraction in percent, ``n/a`` if it is undefined.

    .. code-block:: python

        pct(0.4123)        # '41.2'
    """
    return "n/a" if v is None or not math.isfinite(v) else f"{100 * v:.{digits}f}"


def number(v: float | None, digits: int = 1) -> str:
    """A number with fixed digits, ``n/a`` if it is undefined.

    .. code-block:: python

        number(2.345, 2)        # '2.35'
    """
    return "n/a" if v is None or not math.isfinite(v) else f"{v:.{digits}f}"


def grid(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A Markdown table.

    .. code-block:: python

        grid(["System", "Recall"], [["Spotiflow", "41.2"]])
    """
    return "\n".join("| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *rows))


def points_of(v: float, digits: int = 1) -> str:
    """A difference in points with its sign; a rounded zero has none.

    .. code-block:: python

        points_of(-0.0002)        # '0.0'
    """
    r = round(100 * float(v), digits)
    return f"{r:+.{digits}f}" if r else f"{0:.{digits}f}"


def signed(e: Mapping[str, Any], digits: int = 1) -> str:
    """A difference in points with its interval.

    .. code-block:: python

        signed({"delta": 0.021, "low": 0.004, "high": 0.04})        # '+2.1 [+0.4, +4.0]'
    """
    if not math.isfinite(e["delta"]):
        return "n/a"
    if not math.isfinite(e["low"]):
        return points_of(e["delta"], digits)
    return f"{points_of(e['delta'], digits)} [{points_of(e['low'], digits)}, {points_of(e['high'], digits)}]"


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------


def learning_table(s: Study) -> pd.DataFrame:
    """The per-pass history of every fit in one table.

    .. code-block:: python

        learning_table(s)[["system", "seed", "pass", "val_all50"]]
    """
    rows = [pd.read_csv(s.first.layout.fit_dir(k, seed) / "history.csv").assign(system=k, seed=seed)
            for seed in s.seeds for k in (SHARED, *FITTED)]
    return pd.concat(rows, ignore_index=True)


def cost_table(s: Study) -> pd.DataFrame:
    """Seconds, updates and peak GPU memory of every fit; the shared fit is a cost of all four systems of its seed.

    .. code-block:: python

        cost_table(s)[["system", "seed", "updates", "train_seconds"]]
    """
    rows = []
    for seed in s.seeds:
        for k in (SHARED, *FITTED):
            r = finished(s.first, f"fit-{fit_name(k, seed)}")["record"]
            seen = pd.read_csv(s.first.layout.fit_dir(k, seed) / "history.csv")
            peak = float(seen["gpu_peak_bytes"].max()) / 1e9 if "gpu_peak_bytes" in seen else math.nan
            rows.append({"system": k, "seed": seed, "passes": r["passes"], "updates": r["updates"],
                         "train_seconds": r["train_seconds"], "peak_gpu_gb": peak,
                         "role": "shared" if k == SHARED else "incremental"})
    return pd.DataFrame(rows)


def warnings_of(s: Study, learning: pd.DataFrame, scored: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Signs of trouble in the fits that limit a conclusion: still improving, collapsed, overflow, unstable starts.

    .. code-block:: python

        warnings_of(s, learning, scored)        # []
    """
    out = []
    for (system, seed), h in learning[learning["system"] != SHARED].groupby(["system", "seed"], sort=False):
        name, v = fit_name(system, seed), h["val_all50"].to_numpy(float)
        if len(v) > 1 and v[-1] - v[-2] > 0.01:
            out.append(f"{name} still gained {100 * (v[-1] - v[-2]):.1f} points of panel recall in its last pass, so "
                       "it may be undertrained")
        if not np.isfinite(h["train_loss"].to_numpy(float)[1:]).all():
            out.append(f"{name} had a non-finite training loss")
        if "train_overflow" in h and h["train_overflow"].iloc[-1] > 0:
            out.append(f"{name} met training frames with more sites than queries")
        spread = s.first.layout.proposals / f"{name}_start_draws.csv"
        if spread.is_file():
            t = pd.read_csv(spread)["val_all50"]
            if t.max() - t.min() > 0.01:
                out.append(f"{name}: panel recall varies by {100 * (t.max() - t.min()):.1f} points with the start")
        empty = scored[name]["lists"][system]["frames_without_detections"] if name in scored else 0
        if empty:
            out.append(f"{name} has {empty} frames without any detection")
    return out


def export_tables(s: Study, results: Sequence[tuple[str, int]], folder: Path) -> dict[str, pd.DataFrame]:
    """Copy the published tables into the package, small ones as CSV, large ones as Parquet.

    .. code-block:: python

        export_tables(s, results, package / "tables")["scorecard"]
    """
    folder.mkdir(parents=True, exist_ok=True)
    names = ["scorecard", "flow_scorecard", "effects", "flow", "points", "counts", "center_errors", "rescues",
             "pair_rescues"]
    names += ["fcunet_recipes"] if (s.layout.scored / "fcunet_recipes.parquet").is_file() else []
    out = {k: pd.read_parquet(s.layout.scored / f"{k}.parquet") for k in names}
    out["curves"] = pd.concat([pd.read_parquet(paths(s, *r)["curves"]) for r in results], ignore_index=True)
    out |= {"learning": learning_table(s), "training_cost": cost_table(s),
            "fcunet_probe": pd.read_csv(s.first.layout.fcunet / "contract_panel.csv")}
    if receipt(s, "latency") is not None:
        out["latency"] = pd.read_parquet(s.layout.accounting / "latency.parquet")
    for k, t in out.items():
        t.to_parquet(folder / f"{k}.parquet", index=False) if len(t) > 5000 else t.to_csv(folder / f"{k}.csv",
                                                                                         index=False)
    return out


def draw_overlays(s: Study, results: Sequence[tuple[str, int]], folder: Path, names: Mapping[str, str]) -> list[str]:
    """The preselected frames with the outcome of every system; learned systems show their first seed.

    .. code-block:: python

        draw_overlays(s, results, package / "figures", names)
    """
    path = s.layout.manifest / "examples.parquet"
    if not path.is_file():
        return []
    raw = np.load(s.layout.fcunet / "meas.npy", mmap_mode="r")
    sites = pd.read_parquet(s.layout.references / "primary_sites.parquet", columns=["frame", "row", "col"])
    cutoffs = finished(s.first, "choices")["record"]["cutoffs"]
    own = {k: (pd.read_parquet(paths(s, k, seed)["events"], columns=["frame", "row", "col", "logit", "status"]),
               pd.read_parquet(paths(s, k, seed)["sites"], columns=["found"])["found"].to_numpy(bool), cutoffs[
                   fit_name(k, seed)]) for k, seed in results if seed == 0}
    written = []
    for r in pd.read_parquet(path).sort_values(["kind", "alpha_mrad"]).to_dict("records"):
        here, lists = (sites["frame"] == r["frame"]).to_numpy(), []
        for k, (ev, found, cut) in own.items():
            shown = ev[(ev["frame"] == r["frame"]) & (ev["logit"] >= cut[r["kind"]]) & ev["status"].isin((TP, FP))]
            lists.append((names[k], shown, sites[here & ~found]))
        written.append(f"example_{r['kind']}_{int(r['alpha_mrad'])}mrad.png")
        view = {"Z": "zone view", "F": "free view"}[r["kind"]]
        G.overlay(folder / written[-1], np.asarray(raw[int(r["frame"])]), f"{view}, {int(r['alpha_mrad'])} mrad, "
                  f"{int(r['thickness_A'])} Å: outcomes at the real cutoffs", lists)
    return written


# ---------------------------------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------------------------------


def sentence(v: Mapping[str, Any], new: str, reference: str) -> str:
    """One comparison in plain words with its numbers.

    .. code-block:: python

        sentence(verdict, "Ordinary DETR", "Spotiflow")
    """
    if v["primary"] is None:
        return f"{new} against {reference}: {READING['unresolved']} ({v.get('reason', '')})."
    e, reading = v["primary"], READING[v["verdict"]]
    if v["verdict"] == "worse" and max(e["seeds"]) > 0:
        reading = "a loss on average, but the seeds disagree"
    text = (f"{new} against {reference}: {reading}, {signed(e)} points of recall, seeds "
            + " and ".join(points_of(x) for x in e["seeds"]))
    if v.get("reason"):
        return f"{text}. These numbers describe and decide nothing: {v['reason']}."
    if v["failed_guards"]:
        guards = {"visible": "visible-site recall", "bright_ref": "bright true-site recall",
                  "bright_fp": "bright FP per frame"}
        text += "; failed guardrails: " + ", ".join(guards[k] for k in v["failed_guards"])
    if v.get("worsened"):
        text += "; worse in " + ", ".join(v["worsened"])
    return text + "."


def flow_sentence(system: str, d: Mapping[str, Any], flow: pd.DataFrame, names: Mapping[str, str]) -> str:
    """What the flow does to the recall and to the centers of one system, in plain words.

    .. code-block:: python

        flow_sentence("ordinary", decisions, tables["flow"], names)
    """
    e = d["flow"][system]
    one, half = e["all@50_1px"], e["all@50_0.5px"]
    text = {1: "helps", 0: "has no clear effect on", -1: "hurts"}
    sign = [int(np.sign(x["low"])) if np.sign(x["low"]) == np.sign(x["high"]) and all(
        np.sign(v) == np.sign(x["low"]) for v in x["seeds"]) else 0 for x in (one, half)]
    own = flow[(flow["system"] == system) & flow["scope"].isin(KINDS) & (flow["radius_px"] == 1.0)]
    n, moved = own[["gained", "lost", "same_matches"]].sum(), own["mean_change_px"] * own["same_matches"]
    change = float(moved.sum() / n["same_matches"]) if n["same_matches"] else math.nan
    return (f"{names[system]}: it {text[sign[0]]} recall within 1 px ({signed(one, 2)}) and {text[sign[1]]} recall "
            f"within 0.5 px ({signed(half, 2)}); within 1 px it gains {int(n['gained']):,} and loses "
            f"{int(n['lost']):,} sites, and moves centers that stay on their site by {change:+.3f} px on average.")


def agreement(effects: pd.DataFrame, new: str, reference: str) -> str:
    """In how many seeds and cells of view and angle the all-site recall changes in the direction of the mean.

    .. code-block:: python

        agreement(tables["effects"], "diffusion", "ordinary")
    """
    own = effects[(effects["new"] == new) & (effects["reference"] == reference) & (effects["quantity"] == "all@50")]
    if own.empty:
        return ""
    whole = own[own["scope"] == "ZF"].iloc[0]
    seeds = [whole[k] for k in whole.index if k.startswith("effect_seed")]
    cells = own[own["scope"].isin([f"{k}_{a}" for k in KINDS for a in (1, 2, 4)])]["delta"]
    same = [int((np.sign(np.asarray(v, float)) == np.sign(whole["delta"])).sum()) for v in (seeds, cells)]
    return (f" The sign of the mean holds in {same[0]} of {len(seeds)} seeds and {same[1]} of {len(cells)} cells of "
            "view and angle.")


def answers(s: Study, d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]
            ) -> list[str]:
    """Plain-language answers to the four questions of the brief.

    .. code-block:: python

        answers(s, decisions, tables, names)
    """
    c, own = d["comparisons"], d["selected"]

    def says(new: str, reference: str) -> str:
        key = f"{new} - {reference}"
        return sentence(c[key], names[new], names[reference]) if key in c else \
            f"{names[new]} against {names[reference]}: not part of this run."

    first = ("**Does replacing the heatmap improve detection when all systems keep the same trainable refinement?** "
             + " ".join(says(k, BASE) for k in FITTED[1:]))
    second = "**Does diffusion beat ordinary DETR, and does contrastive training add to it?** " + " ".join(
        says(*k) + agreement(tables["effects"], *k) for k in (("diffusion", "ordinary"), ("advanced", "diffusion")))
    second += " " + says("advanced", "ordinary") + " If only this last one is a gain, it belongs to the combination."
    third = "**What does applying the flow change?** " + " ".join(
        flow_sentence(k, d, tables["flow"], names) for k in FITTED if k in d["flow"])
    out, text = [first, second, third], "**Does the selected system beat the released FCU-Net?** " + says(own, FCUNET)
    back = d.get("selected_against_fcunet", {}).get("backward")
    if back and back["verdict"] != "unresolved":
        text += f" In the other direction: {READING[back['verdict']]} for FCU-Net."
    rows = tables["scorecard"].set_index("system")
    if own in rows.index and FCUNET in rows.index:
        a, b = rows.loc[own], rows.loc[FCUNET]
        text += (f" Weak sites found: {pct(a['weak_recall'])}% against {pct(b['weak_recall'])}%; bright false "
                 f"positives per frame: {number(a['bright_fp'], 2)} against {number(b['bright_fp'], 2)}")
        if "latency_ms_batch1" in rows:
            text += f"; one frame takes {number(a['latency_ms_batch1'])} against {number(b['latency_ms_batch1'])} ms"
            peak = tables["latency"][tables["latency"]["batch"] == 1].set_index("system")["peak_bytes"]
            if FCUNET in peak and pd.notna(peak[own]) and pd.notna(peak[FCUNET]):
                text += f" and {peak[own] / 1e9:.2f} against {peak[FCUNET] / 1e9:.2f} GB of GPU memory"
        cost = tables["training_cost"]
        hours = cost[cost["system"].isin((SHARED, own))]["train_seconds"].sum() / 3600
        text += (f". Training both seeds of {names[own]} took {hours:.2f} GPU-hours with the shared start; FCU-Net is "
                 "used as released, and the cost of its training is not published.")
    return [*out, text]


def decision_text(s: Study, d: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """The selection of Run 1, or what Run 2 confirmed of it.

    .. code-block:: python

        decision_text(s, decisions, names)
    """
    own = d["selected"]
    if s.mode == "confirm":
        held = [x for x in d["claims"] if x["status"] in ("confirmed", "unconfirmed")]
        return f"Run 1 selected {names[own]}. " + ("; ".join(
            f"{' against '.join(names[k] for k in x['contrast'].split(' - '))}: {x['status']}" for x in held)
            or "Run 1 claimed no useful gain, so there is nothing to confirm") + "."
    leader = d["selection"]["numerical_leader"]
    text = "**Keep Spotiflow.**" if own == BASE else f"**Switch to {names[own]}.**"
    text += " No center detector passed the rule for a useful gain over it." if own == BASE else \
        " It passed the rule for a useful gain, both seeds and all guardrails."
    if leader != own:
        text += f" The highest recall belongs to {names[leader]}, which did not pass the rule."
    return text + " This choice is exploratory: it was made on validation families."


def flow_tables(d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Before and after the flow for the four learned systems: recall at three radii, then sites and centers.

    .. code-block:: python

        flow_tables(decisions, tables, names)
    """
    card, rows = tables["flow_scorecard"].set_index(["system", "quantity"]), []
    for k in [x for x in FITTED if x in d["flow"]]:
        for quantity, title in (("recall", "2 px"), ("recall_1px", "1 px"), ("recall_0.5px", "0.5 px")):
            r = card.loc[(k, quantity)]
            rows.append([names[k], title, pct(r["raw"]), pct(r["refined"]), signed(r), " / ".join(
                points_of(r[x]) for x in r.index if str(x).startswith("effect_seed") and pd.notna(r[x]))])
    flow, lines = tables["flow"], []
    flow = flow[flow["scope"].isin(KINDS)]
    for (k, radius), own in flow.groupby(["system", "radius_px"], sort=False):
        n = own[[x for x in own if x not in ("system", "seed", "scope", "radius_px")]].sum()
        fallback = sum(n[x] for x in n.index if x.startswith("fallback_"))
        weight = own["same_matches"] / max(n["same_matches"], 1)
        lines.append([names[k], f"{radius:g} px", f"{int(n['eligible']):,}", f"{int(n['gained']):,}",
                      f"{int(n['lost']):,}", f"{int(n['retained']):,}", f"{int(n['switched']):,}",
                      f"{int(fallback):,} of {int(n['candidates']):,}",
                      f"{int(n['pairs_raw']):,} → {int(n['pairs_refined']):,} of {int(n['pairs']):,}",
                      *(number(float((own[x] * weight).sum()), 3) for x in ("raw_mae_px", "refined_mae_px"))])
    return ["## Before and after the flow", "",
            ("The same candidates with the same scores at their raw and at their refined position. Recall of all sites "
             "at 50 false positives per frame, in percent:"), "",
            grid(["System", "Matched within", "Raw", "Refined", "Change, points [95%]", "Seeds"], rows), "",
            ("At the real cutoffs, both seeds and views together. Centers are compared only where the same candidate "
             "finds the same site before and after:"), "",
            grid(["System", "Radius", "Sites", "Gained", "Lost", "Kept", "Moved to another site", "Kept raw position",
                  "Close pairs resolved", "Raw error, px", "Refined error, px"], lines), "",
            "`tables/flow` splits this by view and angle and holds the distribution of the changes.", ""]


def compose(s: Study, d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], figures: Sequence[str],
            flags: Sequence[str], names: Mapping[str, str]) -> str:
    """The text of the report.

    .. code-block:: python

        compose(s, decisions, tables, ["recall_curves.png"], [], names)
    """
    card, points, counts, scopes = tables["scorecard"], tables["points"], tables["counts"], [
        f"{k}_{a}" for k in KINDS for a in (1, 2, 4)]
    deployed = points[points["system"].isin(card["system"]) & (points["radius_px"] == s.cfg["evaluation"]["match_px"])]
    fast = [c for c in card if c.startswith("latency_ms_batch")]
    head = ["System", "Recall @50", "Weak recall", "Visible recall", "Cutoff: precision", "recall", "F1", "Count AP",
            "Strength recall", "IR-AP", "Bright FP/frame", *(f"ms/frame, batch {c[16:]}" for c in fast)]
    rows = [[r["name"], *(pct(r[k]) for k in ("recall", "weak_recall", "visible_recall", "precision",
                                              "recall_at_cutoff", "f1")),
             number(r["count_ap"], 3), pct(r["strength_recall"]), number(r["ir_ap"], 3), number(r["bright_fp"], 2),
             *(number(r[c]) for c in fast)] for r in card.to_dict("records")]
    seeds = [[r["name"], *(" / ".join(pct(r.get(f"{k}_seed{i}")) for i in range(len(s.seeds))) for k in (
        "recall", "weak_recall", "visible_recall", "strength_recall"))] for r in card.to_dict("records")
        if r["system"] != FCUNET]
    protocol = read_json(s.layout.root / "protocol.json")
    kind = "Run 1, exploratory: validation families" if s.mode == "compare" else \
        "Run 2, frozen confirmation: historical test families"
    out = [f"# Rotated Bragg detector study: {kind}", "",
           (f"{d['families']} material families, one zone (Z) and one free (F) view each, 25 depths, 1, 2 and 4 mrad. "
            "Main number: recall of all A8 sites at 50 counted false positives per frame, matched within 2 px. Z and F "
            "count equally, then the two seeds. Learned systems are read at their refined positions, FCU-Net at its "
            "own."), "", "## Decision and scorecard", "", decision_text(s, d, names), "", grid(head, rows), "",
           ("Recalls, precision and F1 in percent. The three columns from *Cutoff* on belong to the real cutoffs, "
            "count AP and IR-AP to the whole list, everything else to 50 false positives per frame. Seeds 0 / 1:"), "",
           grid(["System", "Recall @50", "Weak recall", "Visible recall", "Strength recall"], seeds), ""]
    out += flow_tables(d, tables, names)
    body = []
    for k, v in d["comparisons"].items():
        new, reference = (names[x] for x in k.split(" - "))
        if v["primary"] is None:
            body.append([f"{new} − {reference}", "n/a", "n/a", "n/a", "n/a", "n/a", v["verdict"]])
            continue
        g = v["guards"]
        body.append([f"{new} − {reference}", signed(v["primary"]), " / ".join(points_of(x) for x in v["primary"][
            "seeds"]), signed(g["visible"]), signed(g["bright_ref"]), f"{g['bright_fp']['delta']:+.2f}", v["verdict"]])
    out += ["## Direct contrasts", "", grid(["Comparison", "Recall @50, points [95%]", "Seeds", "Visible recall",
                                             "Bright true sites", "Bright FP/frame", "Verdict"], body), "",
            (f"Intervals: {d['intervals']}, from {s.cfg['evaluation']['bootstrap']['draws']:,} resamples of whole "
             "families. A useful gain needs at least 2 points, both seeds above zero and a lower bound above zero. "
             "Guardrails: lower bounds of visible and bright true-site recall at least −1 point, no more bright false "
             "positives. A missing gain does not show that two systems are equal."), ""]
    if d.get("fcunet_reason"):
        out += [f"The comparisons with FCU-Net decide nothing: {d['fcunet_reason']}.", ""]
    at = deployed[(deployed["point"] == "50") & (deployed["group"] == "all")]
    real = counts.set_index(["system", "seed", "scope"])
    lines = []
    for system, seed in at[["system", "seed"]].drop_duplicates().itertuples(index=False):
        own = at[(at["system"] == system) & (at["seed"] == seed)].set_index("scope")["value"]
        lines.append([f"{names[system]}" + ("" if system == FCUNET else f", seed {seed}"),
                      *(f"{pct(own.get(x))} / {pct(real.loc[(system, seed, x), 'recall'])}" for x in scopes)])
    cells = grid(["System", *(x.replace("_", " ") + " mrad" for x in scopes)], lines)
    out += ["## Views and angles", "", ("Recall in percent at 50 false positives per frame within the cell / at the "
                                        "one real cutoff of the view:"), "", cells, "",
            ("`tables/counts` holds found and eligible sites of every strength quarter, and the real false-positive "
             "rate of every list; `tables/points` the recalls of all groups."), ""]
    outside = counts[counts["scope"].isin(KINDS) & ~counts["rate_in_band"] & counts["system"].isin(card["system"])]
    if len(outside):
        out += ["Real lists outside 45 to 55 false positives per frame: " + "; ".join(
            f"{fit_name(r['system'], r['seed'])} {r['scope']}: {r['fp_per_frame']:.1f}" for r in outside.to_dict(
                "records")) + ".", ""]
    pairs = deployed[(deployed["point"] == "50") & (deployed["group"] == "pair_primary") & deployed["scope"].isin(
        KINDS)]
    errors = tables["center_errors"]
    errors = errors[errors["scope"].isin(KINDS) & errors["system"].isin(card["system"])].groupby("system", sort=False)
    out += ["## Close pairs, center error, strict matching", "", grid(
        ["System", "Pairs 2.5 to 4 px, both found", "Matched sites", "Mean error, px", "RMS", "Median",
         "90th percentile"],
        [[names[k], pct(pairs[pairs["system"] == k]["value"].mean()), f"{int(e['matched'].sum()):,}",
          *(number(e[x].mean(), 2) for x in ("mae_px", "rmse_px", "median_px", "p90_px"))] for k, e in errors]), "",
        ("Errors cover the sites a system finds at its cutoff, so a system that finds more difficult sites can show a "
         "larger error."), ""]
    near = tables["effects"]
    strict = near[near["quantity"].isin(("all@50_1px", "all@50_0.5px")) & (near["scope"] == "ZF")
                  & near["reference"].isin((BASE, FCUNET)) & near["new"].isin(card["system"])]
    for quantity, radius in (("all@50_1px", "1 px"), ("all@50_0.5px", "0.5 px")):
        out += [f"Recall differences with {radius} matching: " + "; ".join(
            f"{names[r['new']]} − {names[r['reference']]} {signed(r)}" for r in strict[
                strict["quantity"] == quantity].to_dict("records")) + ".", ""]
    if "fcunet_recipes" in tables:
        t = tables["fcunet_recipes"]
        t = t[(t["point"] == "50") & (t["group"] == "all")].groupby(["score", "radius_px"], sort=False)["value"].mean()
        used = finished(s.first, "choices")["record"]["recipe"]
        out += ["FCU-Net recipes, mean recall at 50: " + ", ".join(
            f"{a} {b} px {pct(v)}" for (a, b), v in t.items()) + f". Used: {used['score']}, {used['radius_px']} px, "
            "chosen on validation; the earlier rounds used contrast, 3 px.", ""]
    r, p = tables["rescues"], tables["pair_rescues"]
    p, lines = p[p["scope"].isin(KINDS) & (p["group"] == "pair_primary")] if len(p) else p, []
    for (system, seed), own in r[(r["seed"] == r["base_seed"]) | (r["system"] == FCUNET)].groupby(
            ["system", "base_seed"], sort=False):
        lost, near = own["spotiflow_candidate"].astype(bool), p[(p["system"] == system) & (p["base_seed"] == seed)]
        lines.append([f"{names[system]}, against seed {seed}", *(f"{int(v):,}" for v in (
            own["rescues"].sum(), own["rescues"][~lost].sum(), own["rescues"][lost].sum(), own["losses"].sum(),
            near["rescues"].sum(), near["losses"].sum()))])
    out += ["## Sites gained and lost against Spotiflow", "", "Counts at the real cutoffs, over all scored frames:", "",
            grid(["System", "Gained", "without a Spotiflow candidate within 2 px", "with a candidate ranked too low",
                  "Lost", "Close pairs gained", "Close pairs lost"], lines), "",
            "`tables/rescues` splits the sites by view, angle and visibility, `tables/pair_rescues` the pairs.", ""]
    cost = tables["training_cost"].groupby("system", sort=False).agg(
        {"train_seconds": "sum", "updates": "sum", "peak_gpu_gb": "max"})
    out += ["## Training cost", "", grid(["Fit", "Updates, both seeds", "GPU hours, both seeds",
                                          "Peak GPU memory, GB"], [
        ["Shared start of all four" if k == SHARED else names[k], f"{int(v['updates']):,}",
         f"{v['train_seconds'] / 3600:.2f}", number(v["peak_gpu_gb"])] for k, v in cost.iterrows()]), ""]
    captions = {"recall_curves.png": "Recall against false positives", "differences.png": "Direct contrasts",
                "flow.png": "Before and after the flow", "by_angle.png": "Views and angles",
                "learning_curves.png": "Learning curves on a small fixed panel"}
    out += ["## Figures", "", *(f"![{captions.get(f, 'Measured pattern with all outcomes')}](figures/{f})"
                               for f in figures), "", "## Answers", "",
            *(f"{i}. {a}" for i, a in enumerate(answers(s, d, tables, names), 1)), ""]
    plan, revision = finished(s.first, "plan")["record"], protocol["revision"]
    commit = revision.get("commit", "unknown") if isinstance(revision, dict) else revision
    n = read_json(s.first.layout.fit_dir(BASE, s.seeds[0]) / "done.json")["numerics"]
    tf32 = [x for x, on in (("convolutions", n["cudnn_allow_tf32"]), ("matrix products", n["matmul_allow_tf32"])) if on]
    out += ["## Provenance", "",
            (f"Experiment `{s.cfg['experiment_id']}`, protocol `{protocol['identity_sha256'][:16]}`, code `{commit}`. "
             f"Schedule {'+'.join(map(str, plan['plan']))} passes, {plan.get('updates', 0):,} updates, chosen from "
             f"measured prices before the first production update: {plan.get('reason', 'see the plan receipt')}."), "",
            ("Weights are 32-bit floats. "
             + (f"On the GPU {' and '.join(tf32)} use TF32, which rounds their inputs to about three decimal digits"
                if tf32 else "No operation uses TF32")
             + "; the attention between queries uses 16-bit floats (bfloat16), and losses, matching and positions "
               "32-bit floats."), "",
            "An independent recount from the saved lists agreed with every number behind the decisions.", ""]
    limits = [f"- {x}." for x in flags] + [f"- {x[0].upper()}{x[1:].rstrip('.')}." for x in protocol["statements"]]
    if plan.get("limited_evidence"):
        limits.insert(0, "- The schedule is one of the two shortest fallbacks, so all fits are limited evidence about "
                         "trained models.")
    probe = read_json(s.first.layout.fcunet / "acceptance.json")["probe"]
    limits.append("- FCU-Net maps agree better with the target when the model gets the probe of the frame instead of "
                  "that of another angle on " + ", ".join(
                      f"{v['positive']} of {v['frames']} frames at {k} mrad (median {v['median_gain']:+.3f})"
                      for k, v in probe["angles"].items()) + " of the training panel. "
                  + " and ".join(str(a) for a in probe["decided_by"]) + " mrad decide; every frame gets its own probe. "
                  "`tables/fcunet_probe` holds every frame with its thickness and crowding.")
    overlap = s.layout.fcunet / "overlap.json"
    seen = read_json(overlap)["views"] if overlap.is_file() else {}
    if seen:
        limits.append(f"- {seen['possible']} of {sum(seen.values())} scored views are in the simulation library behind "
                      "the released FCU-Net. Whether it was trained on them is not published; that could only help it.")
    if s.mode == "confirm":
        limits.append("- The test families were used in earlier rounds, so this confirmation holds for this archive "
                      "and this frozen protocol only.")
    limits += ["- Intervals describe the choice of families. Two seeds show little about training variation.",
               "- Simulated patterns only; nothing here was measured on an experiment."]
    return "\n".join([*out, "## Strength of the evidence", "", *limits, ""])


def write_report(s: Study, results: Sequence[tuple[str, int]]) -> dict[str, Any]:
    """Write the package of a run: ``report.md``, ``tables`` and ``figures``.

    .. code-block:: python

        write_report(s, results)["figures"]
    """
    done = receipt(s, "report")
    if done is not None and (s.package / "report.md").is_file():
        return done["record"]
    finished(s, "recount")
    names = {k: v["name"] for k, v in s.cfg["systems"].items()}
    d = read_json(s.layout.root / "decisions.json")
    order = [f"{a} - {b}" for a, b in CONTRASTS]                  # the file is sorted by name
    d["comparisons"] = {k: d["comparisons"][k] for k in order if k in d["comparisons"]}
    if s.package.is_dir():
        shutil.rmtree(s.package)                                  # only ever holds what this function wrote
    tables, folder = export_tables(s, results, s.package / "tables"), s.package / "figures"
    budget = float(s.cfg["evaluation"]["budget"])
    G.recall_curves(folder / "recall_curves.png", tables["curves"], tables["counts"], budget, names)
    G.differences(folder / "differences.png", d["comparisons"], s.cfg["rules"], names)
    G.by_angle(folder / "by_angle.png", tables["points"][
        tables["points"]["radius_px"] == s.cfg["evaluation"]["match_px"]], budget, names)
    if s.mode == "compare":
        G.learning_curves(folder / "learning_curves.png", tables["learning"], names)
    G.flow_effects(folder / "flow.png", tables["flow_scorecard"], names)
    figures = [f for f in ("recall_curves.png", "flow.png", "differences.png", "by_angle.png", "learning_curves.png")
               if (folder / f).is_file()] + draw_overlays(s, results, folder, names)
    scored = {fit_name(*r): finished(s, f"scored-{fit_name(*r)}")["record"] for r in results}
    text = compose(s, d, tables, figures, warnings_of(s, tables["learning"], scored), names)
    (s.package / "report.md").write_text(text)
    write_json(s.package / "decisions.json", d)
    files = sorted(p for p in s.package.rglob("*") if p.is_file())
    record = {"file": str(s.package / "report.md"), "figures": figures, "files": {
        str(p.relative_to(s.package)): sha256_file(p) for p in files}}
    write_receipt(s, "report", "export", [], record, after=["recount", "decisions"])
    return record


__all__ = ["answers", "compose", "decision_text", "flow_tables", "sentence", "warnings_of", "write_report"]
