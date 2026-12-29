"""The results of Round B in Markdown. It decides nothing, so no receipt depends on this file.

.. code-block:: python

    report_text(b, load_plan(b), {"context": read_json(path)})
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from bragg_spotiflow.roundb.settings import RoundB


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


def report_text(b: RoundB, plan: Mapping[str, Any], known: Mapping[str, Any], order: Sequence[str]) -> str:
    """The results of all evaluated stages in Markdown.

    .. code-block:: python

        report_text(b, plan, {"context": content}, ["context"])
    """
    head = plan["reference"]
    lines = [f"# {b.cfg['experiment_id']}", "",
             (f"Reference: {head['arm']} of Round 7, chosen by {head['chosen_by']}, seeds {b.seeds}. Decision of "
              f"Round A: {head['round_a']['arm']}. Queries of the set detectors: {plan['queries']['value']}."), ""]
    if "rationale" in head:
        lines += [f"Rationale: {head['rationale']}", ""]
    for stage in (s for s in order if s in known):
        content = known[stage]
        route = content["route"]
        lines += [f"## {stage}", "", f"Route: {route['status']}" + (f"; run anyway: {route['approval']}"
                                                                    if route["status"] != "supported" else ""), "",
                  "| new | against | role | effect | 95 % interval | coverage | action | reason |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in content["comparisons"]:
            e, d = c["effect"], c["distinct_coverage"]
            low, high = (f"{100 * e[k]:+.1f}" if e[k] is not None else "undefined" for k in ("low", "high"))
            # Round 7 calls the other side of any comparison the reference; here that word names one detector.
            action = c["recommendation"]["action"].replace("the reference", c["compared_with"])
            lines.append(f"| {c['new']} | {c['compared_with']} | {c['role']} | {100 * e['delta']:+.1f} | {low} to "
                         f"{high} | {100 * d['delta']:+.1f} | {action} | "
                         f"{c['recommendation']['reason']} |")
        end, target = content["conclusion"], content["recall_targets"]
        lines += ["", f"Endpoint: {content['comparisons'][0]['endpoint']} (percent or points).", "",
                  f"Replace the reference: {'yes' if end['replace_reference'] else 'no'} ({end['reason']}).", "",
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
    if "diffusion_gate" in known:
        gate = known["diffusion_gate"]
        lines += [f"Denoising arms: {'open' if gate['open'] else 'closed'} ({gate['reason']}).", ""]
    return "\n".join(lines) + "\n"


__all__ = ["points_table", "report_text", "views_table"]
