"""Command line: ``python -m bragg_spotiflow ACTION [options]`` (the launcher ``slurm/launch.sh`` wraps it).

Actions: ``env``, ``audit``, ``prepare``, ``benchmark``, ``smoke``, ``train``, ``status``, ``lock``, ``evaluate``,
``report``.

.. code-block:: bash

    python -m bragg_spotiflow audit --full --workers 32
    python -m bragg_spotiflow train --array-index 3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from bragg_spotiflow.config import Layout, fit_ids, load_config, write_json


def main(argv: list[str] | None = None) -> int:
    """Parse the action and run it; returns the process exit code (75 = paused, resumable).

    .. code-block:: python

        main(["status"])
    """
    p = argparse.ArgumentParser(prog="bragg_spotiflow")
    p.add_argument("action", choices=["env", "audit", "prepare", "benchmark", "smoke", "freeze", "train", "status",
                                      "lock", "evaluate", "report"])
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 2) - 1)))
    p.add_argument("--device", default="cuda")
    p.add_argument("--full", action="store_true", help="audit: read every plane (not only metadata)")
    p.add_argument("--subset-stacks", type=int, default=None, help="audit: bounded check on the first N stacks")
    p.add_argument("--split", choices=["train", "validation"], action="append")
    p.add_argument("--fit", default=None, help="train: fit name such as A1-s0")
    p.add_argument("--array-index", type=int, default=None, help="train: index into the 12 fits")
    p.add_argument("--updates", type=int, default=60, help="benchmark: timed updates per setting")
    p.add_argument("--microbatch", type=int, action="append", help="benchmark: microbatch sizes to try")
    p.add_argument("--stage", choices=["predict", "score", "all"], default="all", help="evaluate stage")
    p.add_argument("--notebook", action="store_true", help="report: also execute the results notebook")
    p.add_argument("--chain", action="store_true", help="smoke: whole chain (12 tiny fits, lock, evaluate, report)")
    p.add_argument("--check", action="store_true", help="freeze: only verify the frozen record matches")
    p.add_argument("--incomplete-indices", action="store_true", help="status: print array indices of incomplete fits")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    layout = Layout.from_config(cfg)

    if a.action == "env":
        from bragg_spotiflow.prepare import environment_report

        rep = environment_report(cfg)
        write_json(layout.logs / "environment" / f"env_{os.environ.get('SLURM_JOB_ID', 'local')}.json", rep)
        print(json.dumps(rep, indent=2))
        return 0
    if a.action == "audit":
        from bragg_spotiflow.data import read_catalog
        from bragg_spotiflow.prepare import run_audit

        subset = None
        if a.subset_stacks:
            cat = read_catalog(cfg)
            fixtures = {f["sim_id"] for f in cfg["a7"]["fixtures"]}
            subset = list(cat[cat["sim_id"].isin(fixtures)]["rel_path"]) + list(cat["rel_path"][: a.subset_stacks])
        rec = run_audit(cfg, layout, full=a.full, workers=a.workers, subset_stacks=subset)
        print(json.dumps({k: rec[k] for k in ("stacks_audited", "stacks_ok", "families")}, indent=2))
        print(json.dumps(rec["split"]["counts"], indent=2))
        print(json.dumps({k: v.get("ok") for k, v in rec["a7_fixtures"].items() if isinstance(v, dict)}))
        return 0
    if a.action == "prepare":
        from bragg_spotiflow.prepare import prepare_split

        for split in a.split or ["train", "validation"]:
            rec = prepare_split(cfg, layout, split, a.workers)
            print(json.dumps({k: rec[k] for k in ("split", "frames", "labels") if k in rec}, indent=2))
            if "window_check" in rec:
                print(json.dumps(rec["window_check"], indent=2))
        return 0
    if a.action == "benchmark":
        from bragg_spotiflow.benchmark import run_benchmark

        rec = run_benchmark(cfg, layout, a.device, a.updates, a.microbatch or [16], a.workers)
        print(json.dumps(rec, indent=2))
        return 0
    if a.action == "smoke":
        from bragg_spotiflow.benchmark import run_chain_smoke, run_smoke

        rec = run_chain_smoke(cfg, a.device, a.workers) if a.chain else run_smoke(cfg, layout, a.device, a.workers)
        print(json.dumps(rec, indent=2, default=str))
        return 0
    if a.action == "freeze":
        from bragg_spotiflow.benchmark import check_frozen, freeze_budget

        if a.check:
            check_frozen(cfg, layout)
            print("frozen record matches")
        else:
            print(json.dumps(freeze_budget(cfg, layout)["shared"], indent=2))
        return 0
    if a.action == "train":
        from bragg_spotiflow.benchmark import check_frozen
        from bragg_spotiflow.prepare import environment_report
        from bragg_spotiflow.train import EXIT_PAUSED, FitSpec, run_fit

        environment_report(cfg)
        check_frozen(cfg, layout)
        ids = fit_ids(cfg)
        if a.array_index is not None:
            config_id, seed = ids[a.array_index]
        elif a.fit:
            config_id, seed = a.fit.split("-s")[0], int(a.fit.split("-s")[1])
        else:
            p.error("train needs --fit or --array-index")
        spec = FitSpec.from_config(cfg, config_id, seed)
        rec = run_fit(cfg, layout, spec, a.device, decode_workers=a.workers, label_workers=a.workers)
        print(json.dumps(rec, indent=2, default=str))
        return EXIT_PAUSED if rec.get("status") == "paused" else 0
    if a.action == "status":
        from bragg_spotiflow.evaluate import fit_status

        table = fit_status(cfg, layout)
        if a.incomplete_indices:
            print(" ".join(str(i) for i, st in enumerate(table["state"]) if st != "complete"))
            return 0
        print(table.to_string(index=False))
        print(f"lock: {'present' if layout.lock_path.is_file() else 'absent'}")
        return 0
    if a.action == "lock":
        from bragg_spotiflow.evaluate import write_lock

        lock = write_lock(cfg, layout)
        print(json.dumps({"chosen": lock["chosen_configuration"], "ranking": lock["ranking_val_irap_mean"]}, indent=2))
        return 0
    if a.action == "evaluate":
        from bragg_spotiflow.evaluate import predict_all, score_all

        if a.stage in ("predict", "all"):
            predict_all(cfg, layout, a.device, a.workers)
        if a.stage in ("score", "all"):
            score_all(cfg, layout, a.device)
        return 0
    if a.action == "report":
        from bragg_spotiflow.report import build_report

        path = build_report(cfg, layout, execute_notebook=a.notebook)
        print(path)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
