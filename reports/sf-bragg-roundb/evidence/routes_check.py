"""Routes of both arms from the saved Round A tables, and the Round A decision that they leave unchanged. Read-only.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-roundb/evidence/routes_check.py
"""

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round7 import routing as R7
from bragg_spotiflow.roundb.parents import routing
from bragg_spotiflow.roundb.settings import PROJECT_ROOT, load_roundb

a = load_roundb().a
record = read_json(a.layout.root / "branches.json")
again = R7.routes(a, R7.tables(a, record["reference"]["arm"]))
print(f"Round A keeps {record['reference']['arm']}; its routes, computed again, equal branches.json: "
      f"{again == record['routes']}")
for name in ("roundb.yaml", "roundb_mixed.yaml"):
    b = load_roundb(PROJECT_ROOT / "configs" / name)
    known = routing(b)
    print(f"{name}: reference {known['reference']['arm']}, chosen by {known['reference']['chosen_by']}; next "
          f"comparison: {known['next_comparison']['route']}; budget folder {b.s.layout.budget.name}")
    for r in known["routes"]:
        print(f"  {r['route']}: {r['status']}. {r['reason']}")
