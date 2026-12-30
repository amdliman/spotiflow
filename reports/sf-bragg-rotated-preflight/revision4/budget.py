"""Schedule of Run 1 with one training seed as a function of the measured prices, with the code of the GPU job itself.

The fixture is that of revision 3 (``../revision3/budget.py``): same counts, charges and prices. Only the seed list and
the schedules changed, and both come from ``configs/rotated.yaml``.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-rotated-preflight/revision4/budget.py        # some seconds on a CPU
"""

from __future__ import annotations

import math
from typing import Any

from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, load_study

COUNTS = {"updates_per_pass": 1002, "compare": 5550, "confirm": 9000}      # catalog counts, see `counts` in plan.py
LIMIT, CHARGED = 28800, 2288                                               # seconds; the ledger with Round B
# Prices per update of the ordinary, diffusion and advanced detector, see ../revision3/timing.md. The replay on the
# login GPU gave 0.460, 0.428 and 0.490 s beside 0.164 s for Spotiflow, which takes 0.113 s on a production GPU.
CASES = {"replay, scaled": (0.32, 0.30, 0.34), "assumed": (0.35, 0.35, 0.40), "replay as it is": (0.46, 0.43, 0.49),
         "cautious replay": (0.60, 0.64, 0.66), "much slower": (0.75, 0.75, 0.80)}
BEFORE = ("4+8", "4+7", "4+5", "4+4", "2+3")                               # per seed, budget.txt of revision 3
SESSION = 4 * 3600


def main() -> None:
    """Print the choice for every case with its cost, and the prices at which the choice changes."""
    s = load_study()
    P.counts = lambda s: COUNTS
    base = P.prices(s)
    credit = P.usable_credit(s, LIMIT - CHARGED, base["setup"] + base["timing"])

    def choose(centers: tuple[float, ...], pass_end: float = 12.0, wall: float = math.inf) -> dict[str, Any]:
        cost = base | {"update": base["update"] | dict(zip(CENTERS, centers, strict=True)), "timing": 0.0,
                       "pass_end": dict.fromkeys(("shared", *FITTED), pass_end)}
        P.prices = lambda s: cost
        return P.choose_schedule(s, credit, wall)

    def name(plan: list[int] | None) -> str:
        return "none" if plan is None else "{}+{}".format(*plan)

    later = choose((.35, .35, .40))["confirmation_seconds"]
    print("All hours are estimates: the job measures its own prices and then chooses with this same code.")
    print(f"left when the job chooses: {LIMIT} - {CHARGED} charged - {s.cfg['resources']['unrequested_seconds']} never "
          f"requested - {base['setup']:.0f} setup - {base['timing']:.0f} timing = {credit:.0f} s")
    print(f"Run 2, all systems, with margin and reserve in whole minutes: {later} s\n")
    print("Run 1 after its timing. Needed: with margin, reserve and further sessions of 4 h. Both: needed + Run 2.")
    print(f"{'prices of the three center detectors':39s}{'rev. 3':>8s}{'chosen':>8s}{'further':>9s}{'updates':>9s}"
          f"{'expected h':>12s}{'needed s':>10s}{'both s':>8s}{'left s':>8s}{'next longer':>13s}{'both s':>8s}"
          "  sessions")
    for (label, centers), old in zip(CASES.items(), BEFORE, strict=True):
        r = choose(centers, wall=SESSION - base["setup"] - base["timing"])
        rows, i = r["schedules"], [x["plan"] for x in r["schedules"]].index(r["plan"])
        own, longer = rows[i], rows[i - 1] if i else None
        text = (f"{name(longer['plan']):>13s}{longer['needed'] + later:8.0f}" if longer else f"{'-':>13s}{'-':>8s}")
        print(f"{label:17s}{' / '.join(f'{c:.2f}' for c in centers):22s}{old:>8s}{name(r['plan']):>8s}"
              f"{r['horizons']['further']:9,d}{r['updates']:9,d}{(own['work'] + base['finish']) / 3600:12.2f}"
              f"{own['needed']:10.0f}{own['needed'] + later:8.0f}{credit - own['needed'] - later:8.0f}{text}"
              f"  {r['sessions']}, Run 2 {'covered' if r['covers_confirmation'] else 'not covered'}")
    for pass_end in (12.0, 30.0):
        last, text = None, []
        for k in range(150, 2310, 10):
            r = choose((k / 1000,) * 3, pass_end)
            if (now := (name(r["plan"]), r["covers_confirmation"])) != last:
                text.append(f"from {k / 1000:.3f} s {now[0]}"
                            f"{'' if now[1] or now[0] == 'none' else ' (Run 2 not covered)'}")
                last = now
        print(f"\nequal price for the three center detectors, {pass_end:.0f} s per pass end:\n    " + "; ".join(text))


if __name__ == "__main__":
    main()
