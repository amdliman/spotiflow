"""Rehearsal of Run 1 on a few real rotated views of six detector-training parents; everything goes to scratch.

No validation, head, test or withheld stack is opened: three of the six training parents play the validation families,
by a changed role in the tables of this rehearsal only. The numbers of the report it makes mean nothing.

.. code-block:: bash

    export S=/some/scratch PYTHONPATH=src
    python reports/sf-bragg-rotated-preflight/revision3/rehearsal.py prep           # CPU
    python reports/sf-bragg-rotated-preflight/revision3/rehearsal.py gpu 0.31       # share of the GPU memory
    python reports/sf-bragg-rotated-preflight/revision3/rehearsal.py post           # CPU
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

HOME, REAL = Path(os.environ["S"]) / "real", Path(__file__).resolve().parents[4] / "20_spotiflow_runs"
os.environ["BRAGG_SPOTIFLOW_RUNS"], os.environ["BRAGG_ROTATED_CONFIG"] = str(HOME / "runs"), str(HOME / "rotated.yaml")
WORKERS = 8


def make() -> None:
    """A runs folder with copies of the split tables and a configuration for one pass of each kind."""
    for x in ("sf-bragg-v2/audit/families.csv", "sf-bragg-v2/manifest/frames.parquet",
              "sf-bragg-v2/manifest/split.json", "sf-bragg-round6/inner_split.csv", "sf-bragg-round5/inner_split.csv"):
        (HOME / "runs" / x).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / x, HOME / "runs" / x)
    (HOME / "runs" / "cache").symlink_to(REAL / "cache")
    c = yaml.safe_load(Path("configs/rotated.yaml").read_text())
    c |= {"experiment_id": "rehearsal", "package": str(HOME / "package"), "smoke": True}
    c["data"] |= {"round7_primary": None, "expected": {}}
    c["training"]["schedules"] = [[1, 1]]
    c["fcunet"]["panel"] |= {"per_cell": 1, "thicknesses_A": {"Z": [140], "F": [260]}}
    c["evaluation"]["bootstrap"]["draws"] = 200
    c["panels"]["progress"]["frames"] = 16
    (HOME / "rotated.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


def only_training() -> None:
    """Keep six detector-training parents in the allow-list and give three of them the validation role."""
    from bragg_spotiflow.rotated.settings import load_study, receipt, write_receipt

    s = load_study()
    done = receipt(s, "census")
    path, views = (s.layout.manifest / f"{n}.parquet" for n in ("allowed_scan", "views"))
    allowed = pd.read_parquet(path)
    n = allowed.drop_duplicates("child_uuid").groupby(["role", "parent_uuid", "kind"]).size().unstack(fill_value=0)
    own = n.loc["detector"]
    own = own[(own["Z"] >= 1) & (own["F"] >= 1)].assign(n=lambda t: t["Z"] + t["F"]).sort_values("n", ascending=False)
    keep = own.index[[0, len(own) // 5, 2 * len(own) // 5, 3 * len(own) // 5, 4 * len(own) // 5, len(own) - 1]]
    pretend = set(keep[1::2])
    allowed = allowed[allowed["parent_uuid"].isin(keep)]
    allowed["role"] = allowed["role"].where(~allowed["parent_uuid"].isin(pretend), "validation")
    allowed.to_parquet(path)
    table = pd.read_parquet(views)
    table["role"] = table["role"].where(~table["parent_uuid"].isin(pretend), "validation")
    table.loc[(table["reason"] == "") & ~table["parent_uuid"].isin(keep), "reason"] = "not_in_rehearsal"
    table.to_parquet(views)
    write_receipt(s, "census", "census", [s.layout.root / k for k in done["outputs"]], done["record"])
    print(allowed.groupby("role")["parent_uuid"].nunique().to_dict(), "stacks", len(allowed), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep" and not HOME.exists():
        make()
    from bragg_spotiflow.rotated.settings import load_study, receipt

    study, began = load_study(), time.time()
    assert str(study.layout.root).startswith(str(HOME)), study.layout.root
    if sys.argv[1] == "prep":
        from bragg_spotiflow.rotated.census import run_census
        from bragg_spotiflow.rotated.prepare import run_prepare

        if receipt(study, "census") is None:
            run_census(study, WORKERS)
            only_training()
        run_prepare(study, WORKERS)
    elif sys.argv[1] == "gpu":
        import torch

        from bragg_spotiflow.rotated.gpu import run_gpu

        torch.cuda.set_per_process_memory_fraction(float(sys.argv[2]))
        print("exit", run_gpu(study, "cuda", {"start": began, "deadline": began + 6000, "cap": 28800,
                                              "charged_before": 0.0, "job": "rehearsal", "token": None}))
    elif sys.argv[1] == "post":
        from bragg_spotiflow.rotated.evaluate import run_post

        run_post(study, WORKERS)
    print(sys.argv[1], round(time.time() - began, 1), "s")
