"""GPU hours of both runs from given prices per update, with the forecast code that the job itself uses.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-rotated-preflight/budget.py        # some seconds on a CPU
"""

from __future__ import annotations

import numpy as np

from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.settings import CENTERS, load_study

COUNTS = {"updates_per_pass": 1002, "compare": 5550, "confirm": 9000}      # catalog counts, see `counts` in plan.py
USED, UNREQUESTED, BEFORE_CHOICE = 2288, 300, 270                          # seconds; the last is setup and timing
CASES = {"replay scaled by 0.117 / 0.150 (STATUS.md)": (0.31, 0.32, 0.36),
         "replay scaled by 0.113 / 0.150 (plain Spotiflow)": (0.30, 0.31, 0.35),
         "replay not scaled at all": (0.396, 0.405, 0.465),
         "memory-bound kernels gain less": (0.36, 0.37, 0.41),
         "assumed in configs/rotated.yaml": (0.35, 0.35, 0.40)}


def main() -> None:
    """Print the price list, every schedule of every case and the prices at which the choice changes."""
    s = load_study()
    P.counts = lambda s: COUNTS
    base, left = P.prices(s), 14400 - USED - UNREQUESTED - BEFORE_CHOICE
    print("fixed prices in s:", {k: v for k, v in base.items() if k != "update"})
    print(f"left when the job chooses its schedule: 14400 - {USED} - {UNREQUESTED} - {BEFORE_CHOICE} = {left} s\n")

    def choose(prices: tuple[float, ...], pass_end: float = base["pass_end"]) -> dict:
        cost = base | {"update": base["update"] | dict(zip(CENTERS, prices, strict=True)), "pass_end": pass_end}
        P.prices = lambda s: cost
        return P.choose_schedule(s, left)

    for name, prices in CASES.items():
        r = choose(prices)
        print(f"{name}: {' / '.join(map(str, prices))} s")
        print(f"    -> schedule {r['plan']}, Run 2 covered: {r['covers_confirmation']}")
        for plan in P.schedules(s):
            f = P.forecast(s, plan, "compare")
            print(f"    {plan[0]}+{plan[1]}: expected {f['expected'] / 3600:.2f} h, with margin and reserve "
                  f"{f['with_margin'] / 3600:.2f} h")
    f = P.forecast(s, (0, 0), "confirm")
    print(f"Run 2: expected {f['expected'] / 3600:.2f} h, with margin and reserve {f['with_margin'] / 3600:.2f} h")
    for pass_end in (6.0, 12.0, 20.0, 30.0):
        last = None
        print(f"\nEnd of a pass {pass_end:.0f} s, the same price for all three center detectors:")
        for c in np.arange(0.15, 0.50, 0.005):
            r = choose((c, c, c), pass_end)
            if (now := (r["plan"], r["covers_confirmation"])) != last:
                print(f"    from {c:.3f} s: schedule {now[0]}, Run 2 covered: {now[1]}")
                last = now
        r = choose(CASES["replay scaled by 0.117 / 0.150 (STATUS.md)"], pass_end)
        f = P.forecast(s, (2, 3), "compare")
        print(f"    0.31 / 0.32 / 0.36 s: schedule {r['plan']}, Run 2 covered: {r['covers_confirmation']}")
        print(f"    2+3 then: expected {f['expected'] / 3600:.2f} h, with margin and reserve "
              f"{f['with_margin'] / 3600:.2f} h")

    P.prices = lambda s: base
    print("\nUnits of 2+3 at the assumed prices: name, updates, seconds")
    for u in P.units(s, (2, 3), "compare"):
        print(f"    {u['unit']:24s} {u.get('updates', '-'):>6} {u['seconds']:6.0f}")


if __name__ == "__main__":
    main()
