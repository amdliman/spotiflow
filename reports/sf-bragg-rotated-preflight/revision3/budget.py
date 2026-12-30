"""Schedule of Run 1 as a function of the measured prices, with the forecast code that the GPU job itself uses.

Historical: ``budget.txt`` is its output at commit ``e17b7c8`` (two seeds, at most 4 + 8 passes). The script reads the
present settings, so repeating it needs a checkout of that commit. The present forecast is ``../revision4/budget.py``.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-rotated-preflight/revision3/budget.py        # some seconds on a CPU
"""

from __future__ import annotations

import math
from typing import Any

from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, load_study

COUNTS = {"updates_per_pass": 1002, "compare": 5550, "confirm": 9000}      # catalog counts, see `counts` in plan.py
LIMIT, CHARGED = 28800, 2288                                               # seconds; the ledger with Round B
# Prices per update of the ordinary, diffusion and advanced detector, see timing.md. The replay on the login GPU gave
# 0.460, 0.428 and 0.490 s beside 0.164 s for Spotiflow, which takes 0.113 s on a production GPU.
CASES = {"replay, scaled": (0.32, 0.30, 0.34), "assumed": (0.35, 0.35, 0.40), "replay as it is": (0.46, 0.43, 0.49),
         "cautious replay": (0.60, 0.64, 0.66), "much slower": (0.75, 0.75, 0.80)}
SESSION = 4 * 3600


def main() -> None:
    """Print the hours of every schedule, the choice for every case, and the prices at which the choice changes."""
    s = load_study()
    P.counts = lambda s: COUNTS
    base = P.prices(s)
    credit = P.usable_credit(s, LIMIT - CHARGED, base["setup"] + base["timing"])

    def choose(centers: tuple[float, ...], pass_end: float = 12.0, wall: float = math.inf) -> dict[str, Any]:
        cost = base | {"update": base["update"] | dict(zip(CENTERS, centers, strict=True)), "timing": 0.0,
                       "pass_end": dict.fromkeys(("shared", *FITTED), pass_end)}
        P.prices = lambda s: cost
        return P.choose_schedule(s, credit, wall)

    print("All hours are estimates: the job measures its own prices and then chooses with this same code.")
    print(f"left when the job chooses: {LIMIT} - {CHARGED} charged - {s.cfg['resources']['unrequested_seconds']} never "
          f"requested - {base['setup']:.0f} setup - {base['timing']:.0f} timing = {credit:.0f} s")
    print(f"Run 2 with margin and reserve: {choose((.35, .35, .40))['confirmation_seconds'] / 3600:.2f} h\n")
    print("GPU-hours of Run 1 after its timing: expected / with margin, reserve and further sessions of 4 h")
    print(f"{'':39s}" + "".join(f"{a}+{b}".rjust(13) for a, b in P.schedules(s)) + "   chosen, sessions")
    for name, centers in CASES.items():
        r = choose(centers, wall=SESSION - base["setup"] - base["timing"])
        cells = "".join(f"{(x['work'] + base['finish']) / 3600:6.2f} /{x['needed'] / 3600:5.2f}"
                        for x in r["schedules"])
        plan = "none" if r["plan"] is None else "{}+{}".format(*r["plan"])
        later = "Run 2 covered" if r["covers_confirmation"] else "Run 2 not covered"
        prices = " / ".join(f"{c:.2f}" for c in centers)
        print(f"{name:17s}{prices:22s}{cells}   {plan}, {r.get('sessions', 0)}, {later}")
    for pass_end in (12.0, 20.0, 30.0):
        last, text = None, []
        for k in range(150, 1300, 5):
            r = choose((k / 1000,) * 3, pass_end)
            if (now := (r["plan"] and "{}+{}".format(*r["plan"]), r["covers_confirmation"])) != last:
                text.append(f"from {k / 1000:.3f} s {now[0]}{'' if now[1] or not now[0] else ' (Run 2 not covered)'}")
                last = now
        print(f"\nequal price for the three center detectors, {pass_end:.0f} s per pass end:\n    " + "; ".join(text))


if __name__ == "__main__":
    main()
