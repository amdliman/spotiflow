# ruff: noqa
# As it ran on 2026-12-29; only the line breaks were changed. Arguments: prep, gpu <share of the GPU memory>, post.
# $S is a scratch folder.
"""Rehearsal on a few real rotated views (3 detector-training and 3 validation parents); everything goes to scratch."""

import os, shutil, sys, time, json
from pathlib import Path
import pandas as pd, yaml

S = Path(os.environ["S"])
home = S / "real"
REAL = Path("/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs")
os.environ["BRAGG_SPOTIFLOW_RUNS"], os.environ["BRAGG_ROTATED_CONFIG"] = str(home / "runs"), str(home / "rotated.yaml")


def make():
    (home / "runs").mkdir(parents=True)
    for x in (
        "sf-bragg-v2/audit/families.csv",
        "sf-bragg-v2/manifest/frames.parquet",
        "sf-bragg-v2/manifest/split.json",
        "sf-bragg-round6/inner_split.csv",
        "sf-bragg-round5/inner_split.csv",
    ):
        (home / "runs" / x).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / x, home / "runs" / x)
    (home / "runs" / "cache").symlink_to(REAL / "cache")
    c = yaml.safe_load(Path("configs/rotated.yaml").read_text())
    c |= {"experiment_id": "rehearsal", "package": str(home / "package"), "smoke": True}
    c["data"] |= {"round7_primary": None, "expected": {}}
    c["training"]["schedules"] = [[1, 1]]
    c["fcunet"]["panel"] |= {"per_cell": 1, "thicknesses_A": {"Z": [140], "F": [260]}}
    c["evaluation"]["bootstrap"]["draws"] = 200
    c["resources"] |= {"timed_updates": 16, "warmup_updates": 2}
    (home / "rotated.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    if sys.argv[1] == "prep" and not home.exists():
        make()
    from bragg_spotiflow.rotated.settings import load_study, write_receipt, receipt
    from bragg_spotiflow.rotated.census import run_census
    from bragg_spotiflow.rotated.prepare import run_prepare

    s = load_study()
    assert str(s.layout.root).startswith(str(home)), s.layout.root
    t = time.time()
    if sys.argv[1] == "prep":
        fresh = receipt(s, "census") is None
        rec = run_census(s, 16)
        print(
            "census",
            round(time.time() - t, 1),
            rec["blocked"],
            rec["usable"],
            "rejected unrotated",
            rec["rejected_unrotated_folders"],
            flush=True,
        )
        if fresh:
            path = s.layout.manifest / "allowed_scan.parquet"
            a = pd.read_parquet(path)
            v = a.drop_duplicates("child_uuid").groupby(["role", "parent_uuid", "kind"]).size().unstack(fill_value=0)
            d = v.loc["detector"]
            d = d[(d["Z"] >= 1) & (d["F"] >= 1)]
            d = d.assign(n=d["Z"] + d["F"]).sort_values(["n"], ascending=False)
            w = v.loc["validation"]
            w = w[(w["Z"] >= 1) & (w["F"] >= 1)]
            keep = [*d.index[[0, len(d) // 2, len(d) - 1]], *w.index[[0, len(w) // 2, len(w) - 1]]]
            a = a[a["parent_uuid"].isin(keep)]
            a.to_parquet(path)
            print(
                a.groupby(["role", "parent_uuid", "kind"])["child_uuid"].nunique().to_dict(),
                "stacks",
                len(a),
                flush=True,
            )
            q = s.layout.manifest / "views.parquet"
            x = pd.read_parquet(q)
            x.loc[(x["reason"] == "") & ~x["parent_uuid"].isin(keep), "reason"] = "not_in_rehearsal"
            x.to_parquet(q)
            old = json.loads((s.layout.stages / "census.json").read_text())
            write_receipt(s, "census", "census", [s.layout.root / k for k in old["outputs"]], old["record"])
        print(run_prepare(s, 24))
    if sys.argv[1] == "gpu":
        import torch
        from bragg_spotiflow.rotated.gpu import run_gpu

        torch.cuda.set_per_process_memory_fraction(float(sys.argv[2]))
        t = time.time()
        print(
            "exit",
            run_gpu(
                s,
                "cuda",
                {
                    "start": t,
                    "deadline": t + 6000,
                    "cap": 6000,
                    "charged_before": 0.0,
                    "job": "rehearsal",
                    "token": None,
                },
            ),
            time.time() - t,
        )
    if sys.argv[1] == "post":
        from bragg_spotiflow.rotated.evaluate import run_post

        run_post(s, 16)
        print("post", time.time() - t)
