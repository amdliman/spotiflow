"""The results of Round B in Markdown. It decides nothing, so no receipt depends on this file.

.. code-block:: python

    report_text(b, load_plan(b), {"context": read_json(path)})
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from bragg_spotiflow.roundb.settings import RoundB


def report_text(b: RoundB, plan: Mapping[str, Any], known: Mapping[str, Any], order: Sequence[str]) -> str:
    """The results of all evaluated stages in Markdown.

    .. code-block:: python

        report_text(b, plan, {"context": content}, ["context"])
    """
    head = plan["reference"]
    lines = [f"# {b.cfg['experiment_id']}", "", f"Reference: {head['arm']} of Round 7"
             + (" (provisional)" if head.get("provisional") else "") + f", seeds {b.seeds}. Queries of the set "
             f"detectors: {plan['queries']['value']}.", ""]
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
        lines += ["", f"Endpoint: {content['comparisons'][0]['endpoint']} (percent or points).", ""]
        if "interaction" in content:
            i = content["interaction"]
            lines += [(f"Interaction (D3 - D2) - (D1 - D0): {100 * i['delta']:+.1f} points of weak recall "
                       f"({100 * i['low']:+.1f} to {100 * i['high']:+.1f})."), ""]
    if "diffusion_gate" in known:
        gate = known["diffusion_gate"]
        lines += [f"Denoising arms: {'open' if gate['open'] else 'closed'} ({gate['reason']}).", ""]
    return "\n".join(lines) + "\n"


__all__ = ["report_text"]
