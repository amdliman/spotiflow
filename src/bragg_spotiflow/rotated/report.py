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

READING = {"useful gain": "a useful gain", "trade-off": "a gain that breaks a guardrail",
           "smaller gain": "a gain, but smaller than the useful size", "worse": "a loss",
           "useful gain excluded": "no useful gain", "uncertain": "no clear answer",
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


def signed(e: Mapping[str, Any]) -> str:
    """A difference in points with its interval.

    .. code-block:: python

        signed({"delta": 0.021, "low": 0.004, "high": 0.04})        # '+2.1 [+0.4, +4.0]'
    """
    if not math.isfinite(e["delta"]):
        return "n/a"
    if not math.isfinite(e["low"]):
        return f"{100 * e['delta']:+.1f}"
    return f"{100 * e['delta']:+.1f} [{100 * e['low']:+.1f}, {100 * e['high']:+.1f}]"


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
        if name in scored and scored[name]["frames_without_detections"]:
            out.append(f"{name} has {scored[name]['frames_without_detections']} frames without any detection")
    return out


def export_tables(s: Study, results: Sequence[tuple[str, int]], folder: Path) -> dict[str, pd.DataFrame]:
    """Copy the published tables into the package, small ones as CSV, large ones as Parquet.

    .. code-block:: python

        export_tables(s, results, package / "tables")["scorecard"]
    """
    folder.mkdir(parents=True, exist_ok=True)
    names = ["scorecard", "effects", "points", "counts", "center_errors", "rescues"]
    names += ["fcunet_recipes"] if (s.layout.scored / "fcunet_recipes.parquet").is_file() else []
    out = {k: pd.read_parquet(s.layout.scored / f"{k}.parquet") for k in names}
    out["curves"] = pd.concat([pd.read_parquet(paths(s, *r)["curves"]) for r in results], ignore_index=True)
    out |= {"learning": learning_table(s), "training_cost": cost_table(s)}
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
    e = v["primary"]
    text = (f"{new} against {reference}: {READING[v['verdict']]}, {signed(e)} points of recall, seeds "
            + " and ".join(f"{100 * x:+.1f}" for x in e["seeds"]))
    if v.get("reason"):
        return f"{text}. These numbers describe and decide nothing: {v['reason']}."
    if v["failed_guards"]:
        text += "; failed: " + ", ".join({"visible": "visible-site recall", "bright_ref": "bright true-site recall",
                                          "bright_fp": "bright FP per frame"}[k] for k in v["failed_guards"])
    if v.get("worsened"):
        text += "; worse in " + ", ".join(v["worsened"])
    return text + "."


def answers(s: Study, d: Mapping[str, Any], card: pd.DataFrame, names: Mapping[str, str]) -> list[str]:
    """Plain-language answers to the three questions of the brief.

    .. code-block:: python

        answers(s, decisions, tables["scorecard"], names)
    """
    c, own = d["comparisons"], d["selected"]

    def says(new: str, reference: str) -> str:
        key = f"{new} - {reference}"
        return sentence(c[key], names[new], names[reference]) if key in c else \
            f"{names[new]} against {names[reference]}: not part of this run."

    verb = "Keep Spotiflow" if own == BASE else f"Switch to {names[own]}"
    if s.mode == "confirm":
        held = [x for x in d["claims"] if x["status"] in ("confirmed", "unconfirmed")]
        verb = f"Run 1 selected {names[own]}. " + ("; ".join(
            f"{' against '.join(names[k] for k in x['contrast'].split(' - '))}: {x['status']}" for x in held)
            or "Run 1 claimed no useful gain")
    out = ["**Spotiflow or a detector that predicts a set of centers?** " + verb + ". " + " ".join(
        says(k, BASE) for k in FITTED[1:])]
    if s.mode == "compare" and d["selection"]["numerical_leader"] != own:
        out[0] += f" The numerical leader is {names[d['selection']['numerical_leader']]}; it did not pass the rule."
    out.append("**Does diffusion help, and does contrastive training add to it?** " + " ".join(
        (says("diffusion", "ordinary"), says("advanced", "diffusion"), says("advanced", "ordinary")))
        + " If only the last of these is a gain, it belongs to the combination.")
    text = "**Do we beat the released FCU-Net?** " + says(own, FCUNET)
    back = d.get("selected_against_fcunet", {}).get("backward")
    if back and back["verdict"] != "unresolved":
        text += f" In the other direction: {READING[back['verdict']]} for FCU-Net."
    rows = card.set_index("system")
    if own in rows.index and FCUNET in rows.index:
        a, b = rows.loc[own], rows.loc[FCUNET]
        text += (f" Weak sites found: {pct(a['weak_recall'])}% against {pct(b['weak_recall'])}%; bright false "
                 f"positives per frame: {number(a['bright_fp'], 2)} against {number(b['bright_fp'], 2)}")
        if "latency_ms_batch1" in rows:
            text += (f"; milliseconds per single frame: {number(a['latency_ms_batch1'])} against "
                     f"{number(b['latency_ms_batch1'])}")
        text += "."
    return [*out, text]


def compose(s: Study, d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], figures: Sequence[str],
            flags: Sequence[str], names: Mapping[str, str]) -> str:
    """The text of the report.

    .. code-block:: python

        compose(s, decisions, tables, ["recall_curves.png"], [], names)
    """
    card, points, counts, scopes = tables["scorecard"], tables["points"], tables["counts"], [
        f"{k}_{a}" for k in KINDS for a in (1, 2, 4)]
    fast = [c for c in card if c.startswith("latency_ms_batch")]
    head = ["System", "Recall @50", "Weak recall", "Visible recall", "Precision (real cutoff)", "Count AP",
            "Strength recall", "IR-AP", "Bright FP/frame", *(f"ms/frame, batch {c[16:]}" for c in fast)]
    rows = [[r["name"], *(pct(r[k]) for k in ("recall", "weak_recall", "visible_recall", "precision")),
             number(r["count_ap"], 3), pct(r["strength_recall"]), number(r["ir_ap"], 3), number(r["bright_fp"], 2),
             *(number(r[c]) for c in fast)] for r in card.to_dict("records")]
    seeds = [[r["name"], *(" / ".join(pct(r.get(f"{k}_seed{i}")) for i in range(len(s.seeds))) for k in (
        "recall", "weak_recall", "visible_recall"))] for r in card.to_dict("records") if r["system"] != FCUNET]
    protocol = read_json(s.layout.root / "protocol.json")
    kind = "Run 1, exploratory: validation families" if s.mode == "compare" else \
        "Run 2, frozen confirmation: historical test families"
    out = [f"# Rotated Bragg detector study: {kind}", "",
           (f"{d['families']} material families, one zone (Z) and one free (F) view each, 25 depths, 1, 2 and 4 mrad. "
           "Main number: recall of all A8 sites at 50 counted false positives per frame, matched within 2 px. Z and F "
           "count equally, then the two seeds."), "", "## Scorecard", "", grid(head, rows), "",
           ("Recalls and precision in percent. Everything but precision, AP and latency is read at 50 false positives "
           "per frame. Seeds 0 / 1:"), "", grid(["System", "Recall @50", "Weak recall", "Visible recall"], seeds), ""]
    body = []
    for k, v in d["comparisons"].items():
        new, reference = (names[x] for x in k.split(" - "))
        if v["primary"] is None:
            body.append([f"{new} − {reference}", "n/a", "n/a", "n/a", "n/a", "n/a", v["verdict"]])
            continue
        g = v["guards"]
        body.append([f"{new} − {reference}", signed(v["primary"]), " / ".join(f"{100 * x:+.1f}" for x in v["primary"][
            "seeds"]), signed(g["visible"]), signed(g["bright_ref"]), f"{g['bright_fp']['delta']:+.2f}", v["verdict"]])
    out += ["## Paired differences", "", grid(["Comparison", "Recall @50, points [95%]", "Seeds", "Visible recall",
                                               "Bright true sites", "Bright FP/frame", "Verdict"], body), "",
            (f"Intervals: {d['intervals']}, from {s.cfg['evaluation']['bootstrap']['draws']:,} resamples of whole "
            "families. A useful gain needs at least 2 points, both seeds above zero and a lower bound above zero. "
            "Guardrails: lower bounds of visible and bright true-site recall at least −1 point, no more bright false "
            "positives. A missing gain does not show that two systems are equal."), ""]
    at = points[(points["point"] == "50") & (points["group"] == "all")]
    real = counts.set_index(["system", "seed", "scope"])
    lines = []
    for system, seed in at[["system", "seed"]].drop_duplicates().itertuples(index=False):
        own = at[(at["system"] == system) & (at["seed"] == seed)].set_index("scope")["value"]
        lines.append([f"{names[system]}" + ("" if system == FCUNET else f", seed {seed}"),
                      *(f"{pct(own.get(x))} / {pct(real.loc[(system, seed, x), 'recall'])}" for x in scopes)])
    cells = grid(["System", *(x.replace("_", " ") + " mrad" for x in scopes)], lines)
    out += ["## Views and angles", "", ("Recall in percent at 50 false positives per frame within the cell / at the "
            "one real cutoff of the view:"), "", cells, "", ("`tables/counts` holds found and eligible sites of every "
            "strength quarter, and the real false-positive rate of every list."), ""]
    outside = counts[counts["scope"].isin(KINDS) & ~counts["rate_in_band"]]
    if len(outside):
        out += ["Real lists outside 45 to 55 false positives per frame: " + "; ".join(
            f"{fit_name(r['system'], r['seed'])} {r['scope']}: {r['fp_per_frame']:.1f}" for r in outside.to_dict(
                "records")) + ".", ""]
    pairs = points[(points["point"] == "50") & (points["group"] == "pair_primary") & points["scope"].isin(KINDS)]
    errors = tables["center_errors"][tables["center_errors"]["scope"].isin(KINDS)].groupby("system", sort=False)
    near = tables["effects"]
    out += ["## Close pairs, center error, strict matching", "", grid(
        ["System", "Pairs 2.5 to 4 px, both found", "Median error, px", "90th percentile, px"],
        [[names[k], pct(pairs[pairs["system"] == k]["value"].mean()), number(e["median_px"].mean(), 2),
          number(e["p90_px"].mean(), 2)] for k, e in errors]), ""]
    strict = near[(near["quantity"] == "all@50_1px") & (near["scope"] == "ZF")]
    out += ["With 1 px matching the recall differences are: " + "; ".join(
        f"{names[r['new']]} − {names[r['reference']]} {signed(r)}" for r in strict.to_dict("records")
        if r["reference"] in (BASE, FCUNET)) + ".", ""]
    if "fcunet_recipes" in tables:
        t = tables["fcunet_recipes"]
        t = t[(t["point"] == "50") & (t["group"] == "all")].groupby(["score", "radius_px"], sort=False)["value"].mean()
        used = finished(s.first, "choices")["record"]["recipe"]
        out += ["FCU-Net recipes, mean recall at 50: " + ", ".join(
            f"{a} {b} px {pct(v)}" for (a, b), v in t.items()) + f". Used: {used['score']}, {used['radius_px']} px, "
            "chosen on validation.", ""]
    r = tables["rescues"]
    lines = []
    for (system, seed), own in r[r["seed"] == r["base_seed"]].groupby(["system", "seed"], sort=False):
        lost = own["spotiflow_candidate"].astype(bool)
        lines.append([f"{names[system]}, seed {seed}", *(f"{int(v):,}" for v in (
            own["rescues"].sum(), own["rescues"][~lost].sum(), own["rescues"][lost].sum(), own["losses"].sum()))])
    out += ["## Sites gained and lost against Spotiflow", "", "Counts at the real cutoffs, over all scored frames:", "",
            grid(["System", "Gained", "without a Spotiflow candidate within 2 px", "with a candidate ranked too low",
                  "Lost"], lines), "", "`tables/rescues` splits them by view, angle and visibility.", ""]
    cost = tables["training_cost"].groupby("system", sort=False).agg({"train_seconds": "sum", "peak_gpu_gb": "max"})
    out += ["## Training cost", "", grid(["Fit", "GPU hours, both seeds", "Peak GPU memory, GB"], [
        ["Shared start of all four" if k == SHARED else names[k], f"{v['train_seconds'] / 3600:.2f}",
         number(v["peak_gpu_gb"])] for k, v in cost.iterrows()]), ""]
    limits = [f"- {x}." for x in flags] + [f"- {x}." for x in protocol["statements"] if not x.endswith(".")] + [
        f"- {x}" for x in protocol["statements"] if x.endswith(".")]
    overlap = s.layout.fcunet / "overlap.json"
    probe = read_json(s.first.layout.fcunet / "acceptance.json")["checks"]["correct_probe_each_angle"]["value"]
    limits.append("- FCU-Net maps agree better with the target when the model gets the probe of the frame instead of "
                  "that of another angle on " + ", ".join(f"{pct(v)}% ({k} mrad)" for k, v in probe.items())
                  + " of the acceptance panel.")
    seen = read_json(overlap)["views"] if overlap.is_file() else {}
    if seen:
        limits.append(f"- {seen['possible']} of {sum(seen.values())} scored views are in the simulation library behind "
                   "the released FCU-Net. Whether it was trained on them is not published; that could only help it.")
    limits += ["- Intervals describe the choice of families. Two seeds show little about training variation.",
               "- Simulated patterns only; nothing here was measured on an experiment."]
    captions = {"recall_curves.png": "Recall against false positives", "differences.png": "Paired differences",
                "learning_curves.png": "Learning curves on a small fixed panel", "by_angle.png": "Views and angles"}
    revision = protocol["revision"]
    commit = revision.get("commit", "unknown") if isinstance(revision, dict) else revision
    out += ["## Figures", "", *(f"![{captions.get(f, 'Measured pattern with all outcomes')}](figures/"
                               f"{f})" for f in figures), "", "## Provenance", "",
            (f"Experiment `{s.cfg['experiment_id']}`, protocol `{protocol['identity_sha256'][:16]}`, code "
            f"`{commit}`, schedule {'+'.join(map(str, finished(s.first, 'plan')['record']['plan']))} passes. An "
            "independent recount from the saved lists agreed with every number behind the decisions."), "",
            "## Answers", "", *(f"{i}. {a}" for i, a in enumerate(answers(s, d, card, names), 1)), "",
            "## Strength of the evidence", "", *limits, ""]
    return "\n".join(out)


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
    G.by_angle(folder / "by_angle.png", tables["points"], budget, names)
    if s.mode == "compare":
        G.learning_curves(folder / "learning_curves.png", tables["learning"], names)
    figures = [f for f in ("recall_curves.png", "differences.png", "by_angle.png", "learning_curves.png")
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


__all__ = ["answers", "compose", "sentence", "warnings_of", "write_report"]
