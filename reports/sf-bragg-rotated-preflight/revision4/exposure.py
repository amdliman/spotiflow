"""How many different training frames every schedule shows and how many are repeats, with the sampler of the study.

It reads the view table of the finished Round 7 census, no pattern and no label. The preparation of Run 1 computes the
same record from its own census and stores it in the receipt ``schedule``.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-rotated-preflight/revision4/exposure.py        # half a minute on a CPU
"""

from __future__ import annotations

import pandas as pd

from bragg_spotiflow.rotated.sampler import SiblingSchedule, schedule_record
from bragg_spotiflow.rotated.settings import KINDS, load_study
from bragg_spotiflow.round7.sampler import make_triplets


def main() -> None:
    """Print one line per schedule."""
    s = load_study()
    views = pd.read_parquet(s.layout.root.parent / "sf-bragg-round7" / "manifest" / "final_views.parquet")
    views = views[(views["role"] == "detector") & views["kind"].isin(KINDS) & (views["reason"] == "")]
    views = views.sort_values(["parent_uuid", "kind", "child_uuid"])[["parent_uuid", "kind", "child_uuid"]]
    depths = int(s.v2["data"]["n_depths"])
    frames = views.merge(pd.DataFrame({"depth_index": range(depths)}), how="cross").merge(
        pd.DataFrame({"alpha_mrad": [1, 2, 4]}), how="cross")
    frames["frame"] = range(len(frames))
    kept, dropped = make_triplets(frames["parent_uuid"].drop_duplicates().tolist(), depths,
                                  int(s.r7["training"]["triplet_multiple"]), s.r7["panels"])
    schedule = SiblingSchedule(kept, frames, s.cfg["data"]["sibling_text"], s.cfg["experiment_id"])
    record = schedule_record(schedule, frames, dropped, int(s.v2["train"]["effective_batch"]), s.seed,
                             s.cfg["training"]["schedules"])
    print(f"{frames['parent_uuid'].nunique()} parents, {len(views):,} views, {len(frames):,} frames; "
          f"{record['slots']:,} slots and {record['updates_per_pass']:,} updates per pass")
    print(f"{'schedule':>8s}{'updates':>9s}{'further':>9s}{'shown':>9s}{'distinct':>10s}{'repeats':>9s}  times shown")
    for name, p in record["plans"].items():
        times = ", ".join(f"{n:,} x {k}" for k, n in p["times_shown"].items())
        print(f"{name:>8s}{p['updates']:9,}{p['further_updates_per_system']:9,}{p['frames_shown']:9,}"
              f"{p['distinct_frames']:10,}{p['repeats']:9,}  {times}")


if __name__ == "__main__":
    main()
