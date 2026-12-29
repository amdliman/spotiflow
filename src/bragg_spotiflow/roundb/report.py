"""The saved results of Round B for the status command and in Markdown. It decides nothing: no receipt depends on it.

A result counts only while the plan is valid and the receipt of its evaluation is current. Status and report both take
their results from :func:`stage_results`, so neither can show a decision that the other calls stale.

.. code-block:: python

    plan = load_plan(b)
    report_text(b, plan, stage_results(b, plan, ORDER))
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from bragg_spotiflow.config import read_json
from bragg_spotiflow.roundb.settings import RoundB, receipt

MISSING = {"pending": "no finished evaluation is recorded",
           "stale": "the plan or something behind the evaluation changed"}


def stage_results(b: RoundB, plan: Mapping[str, Any] | None, order: Sequence[str]) -> dict[str, dict[str, Any]]:
    """State of every requested or evaluated stage; only a ``current`` one carries its saved ``content``.

    ``plan`` is ``None`` without a valid plan; then nothing is current. ``pending``: no evaluation is recorded.
    ``stale``: one is, but the plan, the code, an input or an output changed since. Nothing is written.

    .. code-block:: python

        stage_results(b, load_plan(b), ["context"])["context"]["state"]        # 'pending', 'stale' or 'current'
    """
    out: dict[str, dict[str, Any]] = {}
    for stage in order:
        path, unit = b.root / "decisions" / f"{stage}.json", f"evaluated-{stage}"
        recorded = (b.s.layout.stages / f"{unit}.json").is_file()
        if plan is not None and receipt(b, unit, hashes=True) is not None:
            out[stage] = {"state": "current", "content": read_json(path)}
        elif recorded or path.is_file() or (plan is not None and stage in plan["requested"]):
            out[stage] = {"state": "stale" if recorded else "pending"}
    return out


def verdict(content: Mapping[str, Any]) -> dict[str, Any]:
    """The declared comparison and, apart from it, the saved conclusion of a stage; nothing is decided again.

    .. code-block:: python

        verdict(content)["stage_conclusion"]["replace_reference"]
    """
    first = next(c for c in content["comparisons"] if c["role"] == "primary")
    end = content["conclusion"]
    return {"primary_comparison": {"comparison": f"{first['new']} against {first['compared_with']}",
                                   "recommendation": _action(first), "reason": first["recommendation"]["reason"]},
            "stage_conclusion": {"candidate": end["candidate"], "effective_baseline": content["reference"]["arm"],
                                 "replace_reference": end["replace_reference"], "reason": end["reason"]}}


def _action(c: Mapping[str, Any]) -> str:
    # Round 7 calls the other side of any comparison the reference; here that word names one detector.
    return c["recommendation"]["action"].replace("the reference", c["compared_with"])


def _cell(values: Any, scale: float, digits: int) -> str:
    known = [v for v in values if v is not None and v == v]
    return f"{scale * sum(known) / len(known):.{digits}f}" if len(known) == len(values) and known else "not reached"


def points_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Operating points of all arms as Markdown, means over the seeds: recalls in percent, errors per frame, px.

    .. code-block:: python

        points_table(content["operating_points"])[0]
    """
    names = [k for k in rows[0] if k not in ("arm", "scope")]
    out = ["| views | arm | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    for r in sorted(rows, key=lambda r: r["scope"], reverse=True):
        cells = [_cell(r[k], *((1, 2) if k in ("median", "p90") or k.startswith("bright_fp") else (100, 1)))
                 for k in names]
        out.append(f"| {r['scope']} | {r['arm']} | " + " | ".join(cells) + " |")
    return out


def views_table(views: pd.DataFrame) -> list[str]:
    """Site groups per view and angle: sites, families and, for every arm, the recall at both thresholds.

    .. code-block:: python

        views_table(pd.read_parquet(folder / "context_views.parquet"))
    """
    arms = list(dict.fromkeys(views["arm"]))
    out = ["| view | mrad | group | sites or frames | families | " + " | ".join(arms) + " |",
           "|---" * (5 + len(arms)) + "|"]
    for (kind, angle, group), g in views.groupby(["kind", "angle", "group"], sort=False):
        mean, rate = g.groupby("arm")[["value", "shared"]].mean(), group.endswith("fp")
        cells = [" / ".join(_cell([mean.loc[a, k]], *((1, 2) if rate else (100, 1))) for k in ("value", "shared"))
                 for a in arms]
        out.append(f"| {kind} | {angle} | {group} | {g['total'].iloc[0]} | {g['families'].iloc[0]} | "
                   + " | ".join(cells) + " |")
    return out


def report_text(b: RoundB, plan: Mapping[str, Any], results: Mapping[str, Mapping[str, Any]],
                gate: Mapping[str, Any] | None = None) -> str:
    """All stages of :func:`stage_results` in Markdown; ``gate`` is the eligibility of the denoising arms, if known.

    .. code-block:: python

        report_text(b, plan, stage_results(b, plan, ORDER))
    """
    head = plan["reference"]
    lines = [f"# {b.cfg['experiment_id']}", "",
             (f"Reference: {head['arm']} of Round 7, chosen by {head['chosen_by']}, seeds {b.seeds}. Decision of "
              f"Round A: {head['round_a']['arm']}. Queries of the set detectors: {plan['queries']['value']}."), "",
             "State at the time of writing; `launch_roundb.sh status` shows whether a result is still current.", ""]
    if "rationale" in head:
        lines += [f"Rationale: {head['rationale']}", ""]
    for stage, result in results.items():
        if result["state"] != "current":
            lines += [f"## {stage}", "", f"{result['state'].capitalize()}: {MISSING[result['state']]}.", ""]
            continue
        content = result["content"]
        route, said = content["route"], verdict(content)
        lines += [f"## {stage}", "", f"Route: {route['status']}" + (f"; run anyway: {route['approval']}"
                                                                    if route["status"] != "supported" else ""), "",
                  "| new | against | role | effect | 95 % interval | coverage | action | reason |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in content["comparisons"]:
            e, d = c["effect"], c["distinct_coverage"]
            low, high = (f"{100 * e[k]:+.1f}" if e[k] is not None else "undefined" for k in ("low", "high"))
            lines.append(f"| {c['new']} | {c['compared_with']} | {c['role']} | {100 * e['delta']:+.1f} | {low} to "
                         f"{high} | {100 * d['delta']:+.1f} | {_action(c)} | "
                         f"{c['recommendation']['reason']} |")
        first, end, target = said["primary_comparison"], said["stage_conclusion"], content["recall_targets"]
        lines += ["", f"Endpoint: {content['comparisons'][0]['endpoint']} (percent or points).", "",
                  f"Primary comparison, {first['comparison']}: {first['recommendation']} ({first['reason']}).", "",
                  (f"Stage conclusion, {end['candidate']} against the effective baseline {end['effective_baseline']}: "
                   f"replace the reference: {'yes' if end['replace_reference'] else 'no'} ({end['reason']})."), "",
                  "Operating points, means over the seeds. `@50`: at 50 false positives per frame. `@recall`: at the "
                  "common recall, " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in target["values"].items())
                  + f" ({target['source']}). Not reached: {', '.join(target['not_reached']) or 'none'}.", "",
                  *points_table(content["operating_points"]), ""]
        views = b.root / "decisions" / f"{stage}_views.parquet"
        if views.is_file():
            lines += [("Views and angles: value at 50 false positives per frame in these frames / at the one "
                       "threshold of the whole view."), "", *views_table(pd.read_parquet(views)), ""]
        lines += ["False positives on F views along the image axes (random directions: 11%; description only): "
                  + ", ".join(f"{r['arm']}-s{r['seed']} {100 * r['false_positives']:.0f}%"
                              for r in content["axes_on_F"])
                  + f"; A8 sites {100 * content['axes_on_F'][0]['a8_sites']:.0f}%.", ""]
        if stage == "refine":
            lines += ["Corrections that fell back to the unrefined center: " + ", ".join(
                f"{k} {sum(n for code, n in r['refinement_status'].items() if code != '0')} of {r['proposals']}"
                for k, r in content["scored"].items()) + ".", ""]
        if "interaction" in content:
            i = content["interaction"]
            lines += [(f"Interaction (D3 - D2) - (D1 - D0): {100 * i['delta']:+.1f} points of weak recall "
                       f"({100 * i['low']:+.1f} to {100 * i['high']:+.1f})."), ""]
    if gate is not None:
        lines += [f"Denoising arms: {'open' if gate['open'] else 'closed'} ({gate['reason']}).", ""]
    return "\n".join(lines) + "\n"


__all__ = ["points_table", "report_text", "stage_results", "verdict", "views_table"]
