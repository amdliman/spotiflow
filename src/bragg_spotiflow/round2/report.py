"""Round 2 status, report and figures, regenerated from saved outputs (no training, no inference).

:func:`build_report` writes ``report/REPORT.md``, figures and tables below the run root and copies the compact part to
``reports/<experiment_id>/``. A run that is not finished gives a report that says which stage is missing and shows
what exists. Every sentence with a number is built from the tables named next to it; statements such as "higher" need
a 95% interval that excludes zero.

.. code-block:: python

    build_report(load_settings())
    print(status_text(load_settings()))
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import code_revision, read_json, sha256_file, write_json
from bragg_spotiflow.round2 import figures as FG
from bragg_spotiflow.round2.evaluate import scored_dir, utc
from bragg_spotiflow.round2.ledger import authorized_hours, used_seconds
from bragg_spotiflow.round2.settings import Settings
from bragg_spotiflow.round2.strata import OVERLAP_NOTE

PRIMARY = "E2 - E1, common epoch"
LONGER = "E1 common - E1 at v2 update count"
FILTER = "learned filter - confidence (E2 common)"
COMPARABLE_FP = 5.0          # FP/frame; a tenth of the 50 FP/frame cap
NOTEBOOK = "Spotiflow_Bragg_Round_2.ipynb"


# ---------------------------------------------------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------------------------------------------------


def stages(s: Settings) -> dict[str, bool]:
    """Which stages have finished, in order.

    .. code-block:: python

        stages(s)["training"]
    """
    lay = s.layout
    return {"audit": (lay.audit / "audit.json").is_file(), "plan": lay.plan_path.is_file(),
            "training": (lay.root / "training.json").is_file(), "lock": lay.lock_path.is_file(),
            "validation scores": (lay.tables / "effects_validation.csv").is_file(),
            "test scores": (lay.tables / "effects_test.csv").is_file(),
            "report": (lay.report_dir / "REPORT.md").is_file()}


def status_text(s: Settings) -> str:
    """Stages, GPU budget, plan and state of every fit as plain text.

    .. code-block:: python

        print(status_text(s))
    """
    lines = [f"run: {s.layout.root}"]
    lines += [f"  {'done   ' if v else 'pending'} {k}" for k, v in stages(s).items()]
    lines.append(f"GPU: {used_seconds(s) / 3600:.2f} h used of {authorized_hours(s):g} h authorized")
    if s.layout.plan_path.is_file():
        p = read_json(s.layout.plan_path)
        lines.append(f"plan: seeds {p['seeds']}, epochs {p['epochs']}, {p['updates_per_epoch']} updates per epoch")
    elif (bad := s.layout.root / "plan_infeasible.json").is_file():
        lines.append("plan: " + read_json(bad)["message"])
    for d in sorted(s.layout.fits.glob("E*-s*")):
        rec = next((read_json(d / n) for n in ("done.json", "status.json") if (d / n).is_file()), None)
        h = pd.read_csv(d / "history.csv") if (d / "history.csv").is_file() else pd.DataFrame()
        state = f"{rec['status']} ({rec['reason']})" if rec else "running or interrupted"
        last = f", update {int(h['update'].iloc[-1])}, panel IR-AP {h['val_irap'].iloc[-1]:.4f}" if len(h) else ""
        lines.append(f"  {d.name}: {state}{last}")
    if (s.layout.root / "training.lock").is_file():
        lock = read_json(s.layout.root / "training.lock")
        lines.append(f"training lock held by run {lock['run']} on {lock['host']} since {lock['utc']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------------------------------


def num(x: Any, digits: int = 3) -> str:
    """A number, or an en dash when undefined.

    .. code-block:: python

        num(float("nan"))   # '–'
    """
    return "–" if x is None or not np.isfinite(float(x)) else f"{float(x):,.{digits}f}"


def pct(x: Any, digits: int = 1) -> str:
    """A share in percent.

    .. code-block:: python

        pct(0.2012)   # '20.1%'
    """
    return "–" if x is None or not np.isfinite(float(x)) else f"{100 * float(x):.{digits}f}%"


def table(rows: Sequence[Sequence[str]], header: Sequence[str]) -> str:
    """A Markdown table.

    .. code-block:: python

        table([["E1", "20%"]], ["model", "weak recall"])
    """
    return "\n".join(["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)])


def direction(r: Mapping[str, Any]) -> str:
    """``higher``, ``lower`` or ``not clearly different`` from the 95% interval of a paired difference.

    .. code-block:: python

        direction({"low": 0.01, "high": 0.03})   # 'higher'
    """
    if not (np.isfinite(r["low"]) and np.isfinite(r["high"])):
        return "undefined"
    return "higher" if r["low"] > 0 else "lower" if r["high"] < 0 else "not clearly different"


class Results:
    """Row lookups in the saved effect and interval tables.

    .. code-block:: python

        Results(ctx, "test").effect(PRIMARY, "weak_cap", "all", "weak_recall")["point"]
    """

    def __init__(self, ctx: FG.Context, split: str) -> None:
        self.split = split
        self.effects, self.intervals = ctx.table(f"effects_{split}"), ctx.table(f"intervals_{split}")

    def effect(self, contrast: str, policy: str, subset: str, metric: str) -> dict[str, Any] | None:
        e = self.effects
        hit = e[(e["contrast"] == contrast) & (e["policy"] == policy) & (e["subset"] == subset)
                & (e["metric"] == metric)]
        return hit.iloc[0].to_dict() if len(hit) else None

    def value(self, cid: str, policy: str, metric: str, subset: str = "all") -> dict[str, Any]:
        t = self.intervals
        hit = t[(t["id"] == cid) & (t["policy"] == policy) & (t["subset"] == subset) & (t["metric"] == metric)]
        return hit.iloc[0].to_dict() if len(hit) else {"point": np.nan, "low": np.nan, "high": np.nan}

    def say(self, contrast: str, policy: str, subset: str, metric: str, percent: bool = False, digits: int = 3
            ) -> str:
        """``b -> a, difference d [low, high]`` in words."""
        r = self.effect(contrast, policy, subset, metric)
        if r is None:
            return "not available"
        f = (lambda x: pct(x)) if percent else (lambda x: num(x, digits))
        unit = (lambda x: f"{100 * x:+.1f} points") if percent else (lambda x: f"{x:+.{digits}f}")
        interval = f"[{unit(r['low'])}, {unit(r['high'])}]"
        return f"{f(r['b'])} → {f(r['a'])}, difference {unit(r['point'])} {interval}"


# ---------------------------------------------------------------------------------------------------------------------
# The five answers and the recommendation
# ---------------------------------------------------------------------------------------------------------------------


def improving(ctx: FG.Context, arm: str) -> dict[str, Any]:
    """Whether panel IR-AP still rose at the end: best of the last two epochs against the best before them.

    .. code-block:: python

        improving(ctx, "E1")["still_improving"]
    """
    step = float(ctx.s.r2["training"]["min_improvement"])
    rows = []
    for fit, h in ctx.history().items():
        if not fit.startswith(arm):
            continue
        v = h.loc[h["kind"] == "epoch", "val_irap"].to_numpy()
        gain = float(v[-2:].max() - v[:-2].max()) if len(v) > 2 else float("nan")
        rows.append({"fit": fit, "epochs": len(v), "last": float(v[-1]), "best": float(v.max()), "gain_last_two": gain})
    gains = [r["gain_last_two"] for r in rows if np.isfinite(r["gain_last_two"])]
    return {"fits": rows, "still_improving": bool(gains) and min(gains) >= step, "known": bool(gains)}


def primary_verdict(res: Results, subset: str = "all") -> dict[str, Any]:
    """Primary comparison: weak recall and realized FP/frame, and whether the FP rates are comparable.

    .. code-block:: python

        primary_verdict(res)["supported"]
    """
    w, f = (res.effect(PRIMARY, "weak_cap", subset, k) for k in ("weak_recall", "fp_per_frame"))
    if w is None or f is None:
        return {"supported": False, "comparable": False, "weak": w, "fp": f}
    comparable = abs(f["point"]) <= COMPARABLE_FP or (f["low"] <= 0 <= f["high"])
    return {"supported": bool(w["low"] > 0 and (comparable or f["point"] < 0)), "comparable": comparable, "weak": w,
            "fp": f}


def answers(ctx: FG.Context) -> list[str]:
    """Answers to the five questions of the brief as Markdown paragraphs.

    .. code-block:: python

        print("\\n\\n".join(answers(ctx)))
    """
    val, test = Results(ctx, "validation"), Results(ctx, "test")
    e1, e2 = improving(ctx, "E1"), improving(ctx, "E2")
    out = []
    trend = ("Panel IR-AP was still rising at the end of E1" if e1["still_improving"] else
             "Panel IR-AP no longer rose by the 0.001 criterion at the end of E1") if e1["known"] else (
        "E1 has too few epochs to judge its trend")
    out.append(
        "**1. Longer C2 training.** Within E1's own schedule (validation), from the v2 update count to the common "
        f"epoch: IR-AP {val.say(LONGER, 'ranked', 'all', 'irap')}; weak recall at the ≤ 50 FP/frame cutoff "
        f"{val.say(LONGER, 'weak_cap', 'all', 'weak_recall', True)}. {trend} "
        f"(change of the best value in the last two epochs: {', '.join(num(r['gain_last_two'], 4) for r in e1['fits'])}"
        f"). E2: {', '.join(num(r['gain_last_two'], 4) for r in e2['fits'])}. The v2 model used a shorter schedule, so "
        f"E1 against v2 C2 on test (IR-AP {test.say('E1 common - v2 C2', 'ranked', 'all', 'irap')}) is descriptive.")

    v, v4 = primary_verdict(test), primary_verdict(test, "alpha=4")
    head = "undefined" if v["weak"] is None else (
        "Yes, at comparable false alarms" if v["supported"] and v["comparable"] else
        "Yes, with fewer false alarms" if v["supported"] else
        "Weak recall rose, but so did false alarms, so the gain is not established" if v["weak"]["low"] > 0 else
        "No; weak recall fell" if v["weak"]["high"] < 0 else "Not established")
    head4 = "undefined" if v4["weak"] is None else (
        "supported" if v4["supported"] else "not supported by the interval and the realized FP rate")
    out.append(
        f"**2. E2 against E1 (primary; test, common epoch, ≤ 50 validation FP/frame).** {head}. Weak recall "
        f"{test.say(PRIMARY, 'weak_cap', 'all', 'weak_recall', True)}; realized FP/frame "
        f"{test.say(PRIMARY, 'weak_cap', 'all', 'fp_per_frame', digits=1)}. At 4 mrad: weak recall "
        f"{test.say(PRIMARY, 'weak_cap', 'alpha=4', 'weak_recall', True)}, FP/frame "
        f"{test.say(PRIMARY, 'weak_cap', 'alpha=4', 'fp_per_frame', digits=1)}; a gain there is {head4}. Strongest-10% "
        f"recall {test.say(PRIMARY, 'weak_cap', 'all', 'strong_recall', True)}; mean position error "
        f"{test.say(PRIMARY, 'weak_cap', 'all', 'mae_px')} px; IR-AP {test.say(PRIMARY, 'ranked', 'all', 'irap')}. "
        + both_errors(test, PRIMARY))

    if test.effect(FILTER, "f1", "all", "fp_per_frame") is None:
        out.append("**3. Learned filter.** Not available: no filter could be fitted (see the lock).")
    else:
        rank = test.effect(FILTER, "ranked", "all", "ap")
        kind = ("changes the ranking itself" if direction(rank) == "higher" else
                "worsens the ranking" if direction(rank) == "lower" else
                "does not clearly improve the ranking, so it mainly moves the operating point")
        out.append(
            "**3. Learned filter (E2, cutoffs of both from the same half of validation).** "
            f"{both_errors(test, FILTER)} AP {test.say(FILTER, 'ranked', 'all', 'ap')}: the filter {kind}. Weak recall "
            f"at the F1 cutoff {test.say(FILTER, 'f1', 'all', 'weak_recall', True)}, at the ≤ 50 cutoff "
            f"{test.say(FILTER, 'weak_cap', 'all', 'weak_recall', True)}.")

    out.append("**4. Label problems (validation).** " + label_answer(ctx))
    out.append("**5. Do the scores agree?** " + agreement_answer(test))
    return out


def both_errors(res: Results, contrast: str) -> str:
    """Whether FP and FN per frame both decreased at the locked F1 policy, with intervals.

    .. code-block:: python

        both_errors(res, PRIMARY)
    """
    fp, fn = (res.effect(contrast, "f1", "all", k) for k in ("fp_per_frame", "fn_per_frame"))
    if fp is None or fn is None:
        return "The F1 operating points are not available."
    a, b = direction(fp), direction(fn)
    verdict = ("both kinds of error decreased" if a == b == "lower" else
               "both kinds of error increased" if a == b == "higher" else
               f"extra detections are {a} and missed references are {b}")
    return (f"At the F1 cutoffs, {verdict}: FP/frame {res.say(contrast, 'f1', 'all', 'fp_per_frame', digits=1)}, "
            f"FN/frame {res.say(contrast, 'f1', 'all', 'fn_per_frame', digits=1)}.")


def label_answer(ctx: FG.Context) -> str:
    """Shares of the audit diagnoses for the E2 common checkpoint against matched random sites.

    .. code-block:: python

        label_answer(ctx)
    """
    parts = []
    for arm in ("E2", "E1"):
        for cid in ctx.primary[arm].values():
            path = ctx.s.layout.audit / cid / "diagnosis.csv"
            if not path.is_file():
                continue
            d = pd.read_csv(path)
            d = d[d["alpha_mrad"].astype(str) == "all"].set_index(["event", "diagnosis"])
            om, chance = d.loc[("FP", "possible_reference_omission")], d.loc[
                ("control_FP", "possible_reference_omission")]
            sp, un = d.loc[("FN", "possible_spurious_reference")], d.loc[("FN", "unresolved")]
            low, fail = d.loc[("FN", "low_observability")], d.loc[("FN", "detector_failure")]
            unf = d.loc[("FP", "unresolved")]
            parts.append(
                f"{cid}: {pct(om['share'])} [{pct(om['low'])}, {pct(om['high'])}] of {om['events']:,} extra detections "
                "sit on a lattice reflection of reference strength with a rejected potential maximum, against "
                f"{pct(chance['share'])} of matched random sites, so roughly "
                f"{pct(max(0, om['share'] - chance['share']))} exceed chance; {pct(unf['share'])} of the extra "
                f"detections stay unresolved. Of {sp['events']:,} missed references, "
                f"{pct(sp['share'])} lack lattice support, {pct(low['share'])} show no disk in dataMeas "
                f"although the test works at that angle, {pct(fail['share'])} are supported and visible, and "
                f"{pct(un['share'])} stay unresolved.")
    tail = ("These shares follow fixed rules (`diagnose`); they are evidence about the reference rule, not corrected "
            "labels.")
    return " ".join([*parts, tail]) if parts else "The audit of the new models is not available."


def agreement_answer(res: Results) -> str:
    """Direction of the primary contrast for each family of scores, and why they can differ.

    .. code-block:: python

        agreement_answer(res)
    """
    items = [("ranked", "ap", "AP (counts)"), ("ranked", "irap", "IR-AP (strength-weighted)"), ("f1", "f1", "F1"),
             ("f1", "S", "count agreement S"), ("f1", "S_int", "strength agreement S_int"),
             ("f1", "munshi_accuracy", "FCU-Net-style accuracy")]
    found = [(n, res.effect(PRIMARY, p, "all", k)) for p, k, n in items]
    found = [(n, r) for n, r in found if r is not None]
    if not found:
        return "The primary comparison is not available."
    ways = {direction(r) for _, r in found}
    text = "; ".join(f"{n} {num(r['b'])} → {num(r['a'])} ({direction(r)})" for n, r in found)
    head = "They point the same way" if len(ways) == 1 else "They do not all point the same way"
    fp, precision = (res.effect(PRIMARY, "f1", "all", k) for k in ("munshi_fp_int", "precision"))
    hide = "" if fp is None or precision is None else (
        f" At the F1 cutoff of E2, extra detections are {pct(1 - precision['a'])} of all detections but carry only "
        f"{pct(fp['a'])} of the predicted strength (family mean): strength-weighted scores barely see faint false "
        "alarms, so they must be read next to the counts.")
    return f"{head}, E2 against E1: {text}.{hide}"


def recommendation(ctx: FG.Context) -> str:
    """One next step, chosen by fixed rules from the primary result, the trend and the audit.

    .. code-block:: python

        recommendation(ctx)
    """
    v = primary_verdict(Results(ctx, "test"))
    seeds = len(ctx.training["seeds"])
    if v["supported"]:
        return ("Keep the E2 objective and run a controlled ablation of its three changes (strength head, weak "
                "weighting, hard negatives)" + (" with a second paired seed" if seeds < 2 else "") +
                ", because this round only measures their combined effect.")
    if improving(ctx, "E1")["still_improving"] or improving(ctx, "E2")["still_improving"]:
        return ("Authorize a longer paired run before changing the method: validation was still improving when "
                "training stopped, so the comparison of E1 and E2 is not at convergence.")
    return ("Do not extend E2. First settle with the blind review panels how many weak references are visible in "
            "dataMeas at all; that bounds what any detector can recover from a single frame.")


LIMITS = f"""\
- One E2 - E1 contrast measures the combined effect of three changes; no part of it can be credited to one of them.
- Intervals resample whole composition families and are conditional on the trained seeds.
- These test families were already studied in v2; results are exploratory.
- An extra detection is a disagreement with A7. The lattice check uses the original structures (independent of A7),
  but it is kinematic: no dynamical scattering, no Ewald-sphere curvature, a fixed 0.05 1/Å width along qz, and the
  simulated thickness and pixel sampling are ignored. It says where a reflection is expected, not that it is visible.
- The visibility test asks for an isolated disk. At angles where it also fails on most found references, invisible
  misses are left unresolved.
- The three angles of a specimen share the structure but not the thermal displacements: their potentials are
  near-copies, not independent confirmation.
- Strengths are A7's potential-derived `I_G`, not integrated CBED intensity.
- FCU-Net-style accuracy follows Munshi et al. 2022 Eqs. 1-4 with A7 references, a predicted strength head and the
  matched part of the *predicted* strength in Eq. 2; it is not comparable with the published benchmark values.
- S_int is adapted from Diebold, Ophus et al. 2025: strict one-to-one pairs, fixed scale w = 1, δ = 2 px = 0.04 1/Å.
- {OVERLAP_NOTE}."""


# ---------------------------------------------------------------------------------------------------------------------
# Tables of the report
# ---------------------------------------------------------------------------------------------------------------------


def operating_table(ctx: FG.Context, split: str) -> str:
    """Locked operating points of the common checkpoints and v2 C2 on one split.

    .. code-block:: python

        print(operating_table(ctx, "test"))
    """
    res = Results(ctx, split)
    rows = []
    for policy in ("weak_cap", "strength_cap", "f1"):
        for arm, seed, cid in ctx.models(split):
            def g(k: str, c: str = cid, p: str = policy) -> float:
                return res.value(c, p, k)["point"]

            rows.append([FG.POLICY[policy], f"{arm} s{seed} (`{cid}`)", num(ctx.lock["cutoffs"][cid][policy]["cutoff"]),
                         num(g("tp_per_frame"), 1), num(g("fp_per_frame"), 1), num(g("fn_per_frame"), 1),
                         pct(g("precision")), pct(g("recall")), num(g("f1")), pct(g("weak_recall")),
                         pct(g("strong_recall")), pct(g("strength_recall")), num(g("mae_px")), num(g("rmse_px")),
                         num(g("S")), num(g("S_int")), num(g("munshi_accuracy"))])
    return table(rows, ["cutoff rule (validation)", "model", "logit cutoff", "found / frame", "extra / frame",
                        "missed / frame", "precision", "recall", "F1", "weak recall", "strongest-10% recall",
                        "strength recall", "MAE px", "RMSE px", "S", "S_int", "FCU-Net-style acc."])


def hundred_weak(ctx: FG.Context, split: str) -> str:
    """What happens to 100 weak reference spots at the primary cutoff, with the miss reasons and the extra count.

    .. code-block:: python

        print(hundred_weak(ctx, "test"))
    """
    reasons = {"no_raw_maximum": "no local maximum", "suppressed_by_nms": "suppressed by a neighbor",
               "displaced_by_refinement": "moved away by refinement", "below_threshold": "below the cutoff",
               "competition": "taken by another reference", "no_candidate_unresolved": "no candidate (stage unknown)"}
    rows = []
    for arm, seed, cid in ctx.models(split):
        t = ctx.scored(cid, split, "strata.csv")
        t = t[t["policy"] == "weak_cap"]
        for name, key, value in (("all", "all", "all"), ("4 mrad", "alpha_mrad", "4")):
            r = t[(t["stratum"] == key) & (t["value"].astype(str) == value)]
            if not len(r) or not r.iloc[0]["weak_n"]:
                continue
            r = r.iloc[0]
            per = 100 / r["weak_n"]
            rows.append([f"{arm} s{seed}", name, num(per * r["weak_found"], 1),
                         *[num(per * r[f"weak_miss_{k}"], 1) if f"weak_miss_{k}" in r and np.isfinite(
                             r[f"weak_miss_{k}"]) else "–" for k in reasons], num(r["fp_per_frame"], 1)])
    return table(rows, ["model", "angle", "found", *reasons.values(), "extra spots per pattern"])


def effects_table(ctx: FG.Context, split: str) -> str:
    """Paired differences of every listed contrast for the main metrics.

    .. code-block:: python

        print(effects_table(ctx, "test"))
    """
    res = Results(ctx, split)
    metrics = [("weak_cap", "all", "weak_recall", True), ("weak_cap", "alpha=4", "weak_recall", True),
               ("weak_cap", "all", "fp_per_frame", False), ("weak_cap", "all", "strong_recall", True),
               ("ranked", "all", "irap", False), ("ranked", "all", "ap", False), ("f1", "all", "fp_per_frame", False),
               ("f1", "all", "fn_per_frame", False), ("f1", "all", "mae_px", False)]
    names = ["weak recall", "weak recall, 4 mrad", "extra / frame (≤ 50 rule)", "strongest-10% recall", "IR-AP", "AP",
             "extra / frame (F1)", "missed / frame (F1)", "MAE px (F1)"]
    rows = []
    for c, g in res.effects.groupby("contrast", sort=False):
        cells = []
        for policy, subset, metric, percent in metrics:
            r = res.effect(c, policy, subset, metric)
            k = 100 if percent else 1
            d = 1 if percent or "per_frame" in metric else 3
            cells.append("–" if r is None else "{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]".format(
                *(k * r[x] for x in ("point", "low", "high")), d=d))
        rows.append([c, str(g["kind"].iloc[0]), str(int(g["seeds"].iloc[0])), *cells])
    return table(rows, ["contrast", "role", "seeds", *names])


def rate_table(ctx: FG.Context, split: str) -> str:
    """Weak recall at the same achieved FP/frame (descriptive; not a deployed cutoff).

    .. code-block:: python

        print(rate_table(ctx, "test"))
    """
    t = ctx.table(f"achieved_rates_{split}")
    marks = sorted(t["rate"].unique())
    rows = []
    for arm, seed, cid in ctx.models(split):
        for subset in ("all", "alpha=4"):
            g = t[(t["id"] == cid) & (t["subset"] == subset)].set_index("rate")
            rows.append([f"{arm} s{seed}", "4 mrad" if subset != "all" else "all",
                         *[pct(g.loc[m, "weak_recall"]) for m in marks]])
    return table(rows, ["model", "angle", *[f"≤ {m:g} FP/frame" for m in marks]])


def disagreement_examples(ctx: FG.Context, split: str) -> pd.DataFrame:
    """Frames of the E2 common checkpoint where S and S_int differ most in each direction (F1 cutoff).

    .. code-block:: python

        disagreement_examples(ctx, "test")
    """
    cid = next(iter(ctx.primary["E2"].values()))
    t = ctx.scored(cid, split, "frames.parquet")
    t = t[(t["policy"] == "f1") & t["S"].notna() & t["S_int"].notna()].assign(
        S_int_minus_S=lambda x: x["S_int"] - x["S"]).sort_values("S_int_minus_S")
    t = pd.concat([t.head(3), t.tail(3)])
    out = t[["frame_id", "alpha_mrad", "thickness_A", "tp", "fp", "fn", "S", "S_int", "munshi_accuracy",
             "munshi_fp_int"]].copy()
    out["precision"] = t["tp"] / (t["tp"] + t["fp"]).replace(0, np.nan)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Figures of the report
# ---------------------------------------------------------------------------------------------------------------------


def make_figures(ctx: FG.Context, out: Path) -> dict[str, Any]:
    """Every figure whose inputs exist, and the counts printed on the overlays (saved as tables).

    .. code-block:: python

        make_figures(ctx, s.layout.report_dir)
    """
    from bragg_spotiflow.round2.review import write_review
    from bragg_spotiflow.round2.training import scored_references
    from bragg_spotiflow.train import load_split

    s, done = ctx.s, stages(ctx.s)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    if not done["validation scores"]:
        return {}
    FG.training_history(ctx, fig / "training_history.png")
    FG.detection_history(ctx, fig / "detection_history.png")
    for split in ("validation", "test"):
        if done[f"{split} scores"]:
            FG.tradeoffs(ctx, fig / f"tradeoffs_{split}.png", split)
            FG.physical_conditions(ctx, fig / f"conditions_{split}.png", split)
            FG.angle_thickness(ctx, fig / f"angle_thickness_{split}.png", split)
            FG.weak_loss_breakdown(ctx, fig / f"weak_loss_{split}.png", split)
            FG.strength_figure(ctx, fig / f"strength_{split}.png", split)
            FG.counts_per_pattern(ctx, fig / f"counts_{split}.png", split)
            FG.effects_figure(ctx, fig / f"effects_{split}.png", split)
    for cid in [*ctx.primary["E1"].values(), *ctx.primary["E2"].values(), *ctx.primary["C2"].values()]:
        if (s.layout.audit / cid / "done.json").is_file():
            FG.reference_audit(ctx, fig / f"reference_audit_{cid}.png", cid)

    val = load_split(s.v2, s.layout, "validation", workers=8)
    refs = scored_references(s, val)
    number = pd.Series(val.frames["frame"].to_numpy(), index=val.frames["frame_id"].to_numpy())
    seed = min(ctx.primary["E1"])

    def views(data: Any, table: pd.DataFrame, frames: Sequence[int]) -> list[FG.FrameView]:
        res = []
        for f in frames:
            row = data.frames.iloc[int(f)]
            res.append(FG.frame_view(s, row, data.inputs[int(f)], table[table["frame"] == f]))
        return res

    counts, compare = [], []
    fit = read_json(s.layout.fits / f"E1-s{seed}" / "fit.json")
    with np.load(next((s.layout.fits / f"E1-s{seed}" / "viz").glob("*.npz"))) as z:
        panel_numbers = sorted(map(int, z.files))
    fixed = number.loc[fit["viz_frames"]].tolist()
    for v, panel in zip(views(val, refs, fixed), panel_numbers, strict=True):
        name = v.frame_id.replace("/", "_").replace("|", "_")
        counts += FG.epoch_overlays(ctx, v, panel, seed,
                                    out / "animations" / f"{v.alpha}mrad_{v.thickness}A_{name[:12]}")
    pd.DataFrame(counts).to_csv(s.layout.tables / "overlay_counts_epochs.csv", index=False)
    by_angle = [f for a in (1, 2, 4) for f in fixed if val.frames.iloc[f]["alpha_mrad"] == a]
    per_angle = by_angle[:: max(1, len(fixed) // 3)]
    compare += FG.comparison_overlay(ctx, views(val, refs, per_angle), per_angle, "validation", seed,
                                     fig / "overlays_validation.png")
    # Failure cases by rule: per angle, the validation frame with the lowest F1 of E2 (at least 20 references).
    t = ctx.scored(ctx.primary["E2"][seed], "validation", "frames.parquet")
    t = t[(t["policy"] == "f1") & (t["n_ref"] >= 20)].assign(f1=lambda x: 2 * x["tp"] / (2 * x["tp"] + x["fp"] + x[
        "fn"])).sort_values(["f1", "frame_id"])
    worst = t.groupby("alpha_mrad")["frame"].first().astype(int).tolist()
    if worst:
        compare += FG.comparison_overlay(ctx, views(val, refs, worst), worst, "validation", seed,
                                         fig / "failure_cases.png")
    write_review(s, val, ctx.primary["E2"][seed], out)
    if done["test scores"]:
        test = load_split(s.v2, s.layout, "test", workers=8)
        pick = pd.Series(test.frames["frame"].to_numpy(), index=test.frames["frame_id"].to_numpy()).loc[
            ctx.lock["test_figure_frames"]].tolist()
        compare += FG.comparison_overlay(ctx, views(test, scored_references(s, test), pick), pick, "test", seed,
                                         fig / "overlays_test.png")
    pd.DataFrame(compare).to_csv(s.layout.tables / "overlay_counts.csv", index=False)
    return {"fixed_validation_frames": fit["viz_frames"], "test_frames": ctx.lock["test_figure_frames"]}


CAPTIONS = [
    ("training_history", "Training history", ("Lines: mean training loss of each epoch; dots: the same loss on the "
     "validation panel in evaluation mode. The components are shown separately because the total objectives "
     "of E1 and E2 differ. In E1 the strength readout is trained on detached features. Star: selected epoch; the stop "
     "reason is under the IR-AP panel.")),
    ("detection_history", "Detection history", ("Validation panel at every epoch. Cutoffs are fixed at the final "
     "values of each arm's common checkpoint, so the curves show the model and not a moving cutoff.")),
    ("tradeoffs_{split}", "Tradeoffs", ("Every cutoff of the common checkpoints. Markers are the locked cutoffs with "
     "their realized FP/frame; gray lines mark 10, 25, 50 and 100 FP/frame. Curves are descriptive.")),
    ("counts_{split}", "Found, missed and extra spots per pattern", "All three counts on one axis."),
    ("effects_{split}", "Primary contrast E2 - E1", ("Dots: paired difference averaged over seeds; bars: 95% intervals "
     "from whole-family resampling shared by both arms.")),
    ("conditions_{split}", "Physical conditions", ("Seed means at the primary cutoff. Strength bins are fixed "
     "quantiles "
     "of the training strengths; bin 0 holds the faintest 1%.")),
    ("angle_thickness_{split}", "Weak recall by angle and thickness", "Seed means at the primary cutoff."),
    ("weak_loss_{split}", "Where weak references are lost", ("Share of weak references that still have a site within "
     "2 px after each step. The last point is the weak recall.")),
    ("strength_{split}", "Predicted against reference strength", ("Matched predictions at the F1 cutoff; color is the "
     "log count. The dotted curve samples the strength map at the reference itself, which removes the effect of "
     "position errors.")),
    ("overlays_validation", "Fixed validation frames", ("Chosen from thickness, crowding and an ID hash before "
     "training. The crop holds the most weak references.")),
    ("overlays_test", "Predeclared test frames", "Fixed in the lock from the manifest alone."),
    ("failure_cases", "Failure cases", ("Per angle, the validation frame with the lowest F1 of E2 (at least 20 "
     "references).")),
]


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------


def audit_section(ctx: FG.Context) -> list[str]:
    """Reference audit tables for every audited model (validation).

    .. code-block:: python

        "\\n".join(audit_section(ctx))
    """
    s = ctx.s
    lines = ["## Reference audit (validation; official labels unchanged)", ""]
    done = sorted(p.parent.name for p in s.layout.audit.glob("*/done.json"))
    if not done:
        return [*lines, "Not run yet.", ""]
    rows = []
    for cid in done:
        d = pd.read_csv(s.layout.audit / cid / "diagnosis.csv")
        d = d[d["alpha_mrad"].astype(str) == "all"]
        for event, g in d.groupby("event", sort=False):
            g = g.set_index("diagnosis")
            rows.append([f"`{cid}`", event, f"{int(g['events'].iloc[0]):,}", *[
                f"{pct(g.loc[k, 'share'])} [{pct(g.loc[k, 'low'])}, {pct(g.loc[k, 'high'])}]" if g.loc[k, "count"]
                else "0" for k in g.index]])
    names = list(g.index)
    lines += [table(rows, ["model", "sites", "n", *[n.replace("_", " ") for n in names]]), "",
              ("`control_FP` is one random site per extra detection, matched on frame, distance from the beam and "
              "local peak density and free of an unclaimed reference: its shares are the chance level of the rules. "
              "The rules are in `round2/evidence.py` (`diagnose`)."), ""]
    enrich, spacing, only = [], [], []
    for cid in done:
        e = pd.read_csv(s.layout.audit / cid / "enrichment.csv")
        for f, name in (("on_ignored_pixel", "on a pixel ignored in training"),
                        ("rejected_within_2px", "rejected A7 candidate within 2 px"),
                        ("rejected_within_2px_z_near7", "… with z between 6 and 7"),
                        ("lattice_support", "lattice support")):
            r = e[(e["event"] == "FP") & (e["feature"] == f)].iloc[0]
            enrich.append([f"`{cid}`", name, f"{int(r['count_events']):,} of {int(r['events']):,}",
                           pct(r["covered_events"]), pct(r["control"]),
                           f"{100 * r['difference']:+.1f} [{100 * r['low']:+.1f}, {100 * r['high']:+.1f}]",
                           pct(r["coverage"])])
        sp = pd.read_csv(s.layout.audit / cid / "spacing.csv")
        n = {k: int(sp[k].sum()) for k in ("removed_by_spacing", "accepted", "fp_near_removed", "fp")}
        spacing.append(f"`{cid}`: {n['removed_by_spacing']} centers removed only by the 3 px spacing rule in "
                       f"{len(sp)} frames ({n['accepted']:,} accepted); {n['fp_near_removed']} of {n['fp']:,} extra "
                       "detections lie next to one")
        ev = read_json(s.layout.audit / cid / "done.json")["events"]
        only.append(f"`{cid}`: {ev.get('lattice_only', 0):,}")
    lines += ["Extra detections against their matched random sites:", "", table(enrich, [
        "model", "feature", "extra detections", "share (with control)", "random sites", "difference, points",
        "control coverage"]), "", "Minimum spacing. " + "; ".join(spacing) + ".", "",
        "Reflections expected at reference strength that neither A7 nor the model lists: " + ", ".join(only) + ".", ""]
    v = s.layout.audit / "view_agreement.csv"
    if v.is_file():
        a = pd.read_csv(v)
        lines += [(f"Views of one specimen at two angles: {pct(a['identical_target'].mean())} identical potentials in "
                  f"{len(a)} pairs, median correlation {num(a['correlation'].median(), 4)}. They are near-copies with "
                  "different thermal displacements, so recurrence at another angle is not independent evidence."), ""]
    sweep = pd.concat([pd.read_csv(s.layout.audit / c / "z_sweep.csv").assign(id=c) for c in done])
    sweep = sweep[sweep["policy"] == s.r2["audit"]["policy"]]
    lines += ["Same predictions and cutoffs under other A7 limits (z = 7 is official and stays so):", "", table(
        [[f"`{r.id}`", f"{r.z_min:g}", f"{r.n_ref:,}", f"{r.fp_to_tp:,}", f"{r.tp_to_fp:,}", pct(r.precision),
          pct(r.recall), pct(r.original_weak_recall), pct(r.reranked_weak_recall)] for r in sweep.itertuples()],
        ["model", "z minimum", "references", "extra → found", "found → extra", "precision", "recall",
         "weak recall, original weak set", "weak recall, re-ranked"]), ""]
    return lines


def detail_section(ctx: FG.Context, split: str) -> list[str]:
    """Matching radius sensitivity, errors on shared matches, quality of the strength head and undefined frames.

    .. code-block:: python

        "\\n".join(detail_section(ctx, "test"))
    """
    radius, head, undefined, res = [], [], [], Results(ctx, split)
    for arm, seed, cid in ctx.models(split):
        t = ctx.scored(cid, split, "ranked.csv")
        t = t[t["subset"] == "all"].set_index("radius_px")
        radius.append([f"{arm} s{seed}", *[num(t.loc[r, k]) if r in t.index else "–" for k in ("irap", "ap")
                                           for r in (1.0, 2.0, 4.0)]])
        done = read_json(scored_dir(ctx.s, cid, split) / "done.json")
        u = done["undefined_frames"]["f1"]
        undefined.append([f"{arm} s{seed}", f"{done['frames']:,}", *[f"{u[k]:,}" if k in u else "–" for k in (
            "S", "S_int", "munshi_accuracy")], *[num(res.value(cid, "f1", f"munshi_accuracy{k}")["point"]) for k in (
                "", "_missing_zero", "_2px")]])
        if arm not in ("E1", "E2"):
            continue
        a = ctx.scored(cid, split, "strength.csv")
        for where, name in (("at_references", "at the reference centers"), ("matched_f1", "at matched predictions")):
            for stratum, value, label in (("all", "all", "all"), ("strength_quartile", "3", "weakest quarter"),
                                          ("alpha_mrad", "4", "4 mrad")):
                r = a[(a["where"] == where) & (a["stratum"] == stratum) & (a["value"].astype(str) == value)]
                if len(r):
                    r = r.iloc[0]
                    head.append([f"{arm} s{seed}", name, label, f"{r['n']:,}", num(r["bias_u"]), num(r["mae_u"]),
                                 num(r["spearman"])])
    m = ctx.table(f"shared_matches_{split}")
    m = m[(m["policy"] == "f1") & (m["shared_references"] > 0)]
    shared = [[r.contrast, str(r.seed), f"{r.shared_references:,}", num(r.b_px), num(r.a_px),
               f"{r.difference:+.3f} [{r.low:+.3f}, {r.high:+.3f}]"] for r in m.itertuples()]
    return [
        f"## Matching radius ({split})", "", "Ranked metrics when the 2 px radius is replaced; 2 px is official.", "",
        table(radius, ["model", *[f"{k} {r} px" for k in ("IR-AP", "AP") for r in (1, 2, 4)]]), "",
        f"## Position error on references found by both models ({split}, F1 cutoffs)", "",
        table(shared, ["contrast a - b", "seed", "shared references", "b px", "a px", "a - b [95%]"]), "",
        f"## Strength head ({split})", "",
        "Errors of `u = (I_G / s)^0.25`. The reference centers separate regression from position error.", "",
        table(head, ["model", "sampled", "references", "n", "bias of u", "MAE of u", "rank correlation"]), "",
        f"## Frames without a defined score ({split}, F1 cutoff)", "",
        ("Left out of the averages; they stay in every count. S needs a spot on either side, S_int strength on either "
         "side, the FCU-Net-style accuracy strength on both."), "",
        table(undefined, ["model", "frames", "S undefined", "S_int undefined", "FCU-Net-style undefined",
                          "FCU-Net-style acc.", "… if no prediction counts as 0", "… with 2 px matching"]), ""]


def setup_section(ctx: FG.Context) -> list[str]:
    """Plan, checkpoints, stop reasons, budget and provenance.

    .. code-block:: python

        "\\n".join(setup_section(ctx))
    """
    s = ctx.s
    plan, lock = read_json(s.layout.plan_path), ctx.lock
    rows = []
    for seed, rec in ctx.training["seeds"].items():
        for a, c in rec["checkpoints"].items():
            st = rec["status"][a]
            rows.append([f"{a} s{seed}", f"{st['epochs_completed']} ({st['reason'].replace('_', ' ')})",
                         f"{rec['common_epoch']} / {rec['common_updates']:,}",
                         ", ".join(f"{k}: `{v['tag']}`" for k, v in c.items()), f"`{c['common']['sha256'][:12]}`"])
    calib = plan["calibration"]
    mined = []
    for fit, h in ctx.history().items():
        h = h[h["kind"] == "epoch"]
        if "train_n_mined" in h and h["train_n_mined"].notna().any():
            last, n = h.iloc[-1], int(s.v2["train"]["effective_batch"])
            mined.append(f"{fit}: {last['train_n_mined'] / n:.1f} of {last['train_n_eligible_negatives'] / n:.1f}")
    grads = [[a, *[num(calib[a]["gradient_norm_on_shared_features"].get(k), 4) for k in (
        "heatmap", "flow", "dice", "weak_reweighting", "mined", "strength")]] for a in ("E1", "E2")]
    return [
        "## Runs", "",
        table(rows, ["fit", "epochs (stop)", "common epoch / updates", "checkpoints", "common checkpoint SHA-256"]), "",
        f"GPU: {used_seconds(s) / 3600:.2f} h used of {authorized_hours(s):g} h authorized. Plan fixed before "
        "training: "
        f"seeds {plan['seeds']}, epochs {plan['epochs']}, one cosine schedule over {plan['horizon_epochs']} epochs. "
        + (f"Limitation: {plan['limitation']}." if plan.get("limitation") else ""), "",
        "Norm of each weighted loss term's gradient on the shared features, from the calibration on training batches:",
        "", table(grads, ["arm", "heatmap", "flow", "0.5 Dice", "weak reweighting", "hard negatives",
                          "0.1 strength"]), "",
        "Hard negatives used, of those eligible, per training frame in the last epoch: " + "; ".join(mined) + ".", "",
        (f"Lock `{sha256_file(s.layout.lock_path)[:12]}` of {lock['created_utc'][:19]}Z fixed cutoffs, filter, "
        f"checkpoints and {lock['test_frames']:,} test frame IDs before any Round 2 use of the test split. "
        "Code: commit "
        f"`{lock['code']['commit'][:12]}`, uncommitted changes {'yes' if lock['code']['status'] else 'no'}."), ""]


def build_report(s: Settings, execute_notebook: bool = False) -> Path:
    """Write REPORT.md with its figures and tables; publish the compact copy unless the configuration forbids it.

    .. code-block:: python

        build_report(load_settings())
    """
    out = s.layout.report_dir
    out.mkdir(parents=True, exist_ok=True)
    ctx, done = FG.Context.load(s), stages(s)
    lines = ["# Spotiflow Round 2: weak Bragg reflections and false detections", ""]
    complete = done["test scores"]
    if complete:
        lines += ["## Main answers", "", ("Differences are `b → a, difference a - b [95% interval]`. *Weak* is the "
                  "weakest quarter of each frame's references by `I_G`; *extra* detections have no unclaimed A7 "
                  "reference within 2 px."), "", *[x for p in answers(ctx) for x in (p, "")],
                  f"**Recommendation.** {recommendation(ctx)}", ""]
    else:
        lines += ["## Status: not finished", "", "No scientific result can be stated yet. Missing: " + ", ".join(
            k for k, v in done.items() if not v and k != "report") + ".", "", "```", status_text(s), "```", ""]
    figures = make_figures(ctx, out)
    split = "test" if complete else "validation"
    if done["validation scores"]:
        lines += [f"## 100 weak reference spots ({split}, ≤ 50 FP/frame cutoff)", "", hundred_weak(ctx, split), "",
                  f"## Locked operating points ({split})", "", operating_table(ctx, split), "",
                  f"## Paired differences ({split})", "", effects_table(ctx, split), "",
                  "## Weak recall at the same achieved rate (descriptive)", "", rate_table(ctx, split), ""]
        ex = disagreement_examples(ctx, split)
        ex.to_csv(s.layout.tables / "agreement_examples.csv", index=False)
        lines += ["## Frames where count and strength agreement differ most (E2, F1 cutoff)", "", table(
            [[f"`{r.frame_id}`", str(r.alpha_mrad), str(r.thickness_A), f"{r.tp:.0f} / {r.fp:.0f} / {r.fn:.0f}",
              pct(r.precision), num(r.S), num(r.S_int), num(r.munshi_accuracy), pct(r.munshi_fp_int)]
             for r in ex.itertuples()], ["frame", "mrad", "Å", "TP / FP / FN", "precision", "S", "S_int",
                                         "FCU-Net-style acc.", "FP share of predicted strength"]), "",
            ("A high S_int with a low S and a small FP share of strength means that faint false alarms are hidden "
             "by the "
            "strength weighting."), "", *detail_section(ctx, split), *setup_section(ctx)]
    lines += audit_section(ctx)
    lines += ["## Figures", ""]
    for name, title, text in CAPTIONS:
        file = f"{name.format(split=split)}.png"
        if (out / "figures" / file).is_file():
            lines += [f"### {title}", "", f"![{title}](figures/{file})", "", text, ""]
    for f in sorted((out / "figures").glob("reference_audit_*.png")):
        cid = f.stem.removeprefix("reference_audit_")
        lines += [f"### Reference audit of {cid}", "", f"![Reference audit of {cid}](figures/{f.name})", "",
                  "Validation, F1 cutoff. Infinite z is drawn at the right edge.", ""]
    if (out / "animations").is_dir():
        lines += [(f"Epoch animations (GIF) and contact sheets: `{out / 'animations'}`. Blind review panels: "
                  f"`{out / 'review'}`; open the answer key in `{out / 'review_key'}` only afterwards."), ""]
    lines += ["## Limits", "", LIMITS, ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    write_json(out / "report.json", {"utc": utc(), "complete": complete, "stages": done, "figures": figures,
                                     "code": code_revision(s.layout.project), "tables": {
                                         p.name: sha256_file(p) for p in sorted(s.layout.tables.glob("*.csv"))}})
    if execute_notebook:
        run_notebook(s)
    if s.r2.get("publish", True):
        publish(s, out)
    return out / "REPORT.md"


def publish(s: Settings, out: Path) -> Path:
    """Copy REPORT.md, figures and small tables to ``reports/<experiment_id>/`` (no GIFs, panels or answer key).

    .. code-block:: python

        publish(s, s.layout.report_dir)
    """
    dest = s.layout.project_reports / s.r2["experiment_id"]
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    (dest / "tables").mkdir(exist_ok=True)
    text = (out / "REPORT.md").read_text().replace(str(s.layout.root), f"<runs>/{s.layout.root.name}")
    (dest / "REPORT.md").write_text(text)
    for f in (out / "figures").glob("*.png"):
        shutil.copy2(f, dest / "figures" / f.name)
    for f in s.layout.tables.glob("*.csv"):
        shutil.copy2(f, dest / "tables" / f.name)
    return dest


def run_notebook(s: Settings) -> Path:
    """Execute the results notebook against this run; the executed copy goes to ``report/``.

    .. code-block:: python

        run_notebook(load_settings())
    """
    import nbformat
    from nbclient import NotebookClient

    src = s.layout.project / "notebooks" / NOTEBOOK
    nb = nbformat.read(src, as_version=4)
    NotebookClient(nb, kernel_name="spotiflow", timeout=1800, resources={"metadata": {"path": str(src.parent)}}
                   ).execute()
    dest = s.layout.report_dir / src.name.replace(".ipynb", ".executed.ipynb")
    nbformat.write(nb, dest)
    return dest


def summary_json(s: Settings) -> str:
    """Stages and main effect rows as JSON (for scripts and the notebook's status cell).

    .. code-block:: python

        json.loads(summary_json(s))["stages"]
    """
    done = stages(s)
    rows = []
    if done["test scores"]:
        e = pd.read_csv(s.layout.tables / "effects_test.csv")
        rows = e[(e["contrast"] == PRIMARY) & (e["subset"].isin(["all", "alpha=4"]))].to_dict("records")
    return json.dumps({"stages": done, "primary": rows}, default=float)
