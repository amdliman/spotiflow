"""A8 command line: ``python -m bragg_spotiflow.a8 ACTION`` (wrapped by ``slurm/launch_a8.sh``).

``run`` executes all stages in order: numerical check against the reference functions, labels of all training and
validation triplets, training caches, comparison with the study, rule lock, review cases with archived detections, and
the verified export. Finished labels and caches are reused. ``env`` and ``status`` change nothing.

.. code-block:: bash

    python -m bragg_spotiflow.a8 run --workers 64
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from bragg_spotiflow.a8.settings import Settings, implementation, load_settings, utc, write_lock
from bragg_spotiflow.config import read_json, write_json


@contextmanager
def timed(s: Settings, stages: dict[str, Any], name: str) -> Iterator[None]:
    """Log one stage and add its wall time and memory peak to ``profile.json``.

    .. code-block:: python

        with timed(s, stages, "labels"):
            label_cohort(s, 64)
    """
    print(f"== {utc()} {name}", flush=True)
    start = time.perf_counter()
    yield
    stages[name] = {"wall_s": round(time.perf_counter() - start, 2),
                    "main_process_max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    write_json(s.root / "profile.json", stages)
    print(f"   {name}: {stages[name]['wall_s']} s", flush=True)


def run(s: Settings, workers: int) -> dict[str, Any]:
    """All stages; returns the export record.

    .. code-block:: python

        run(load_settings(), workers=64)["status"]
    """
    from bragg_spotiflow.a8.checks import Checks
    from bragg_spotiflow.a8.cohort import clear_partial_files, label_cohort, load_triplets
    from bragg_spotiflow.a8.export import export_package
    from bragg_spotiflow.a8.reference import compare_with_study, quick_check
    from bragg_spotiflow.a8.training_cache import build_training_cache

    stages: dict[str, Any] = {}
    clear_partial_files(s.root)
    # Left over from an earlier attempt, the lock would open test planes before this run's rule is frozen.
    s.lock_path.unlink(missing_ok=True)
    print(f"implementation {implementation(s)['sha256']}; {workers} workers; output {s.root}", flush=True)
    with timed(s, stages, "quick_check"):
        checks = Checks(s.root, "quick")
        quick_check(s, checks, workers)
        checks.save()
    with timed(s, stages, "labels"):
        labels = label_cohort(s, workers)
        print(json.dumps(labels, indent=1), flush=True)
        checks = Checks(s.root, "labels")
        checks.add("triplet_coverage", labels["triplets_rejected"] == 0, f"{labels['triplets_labelled']} triplets "
                   f"labelled, {labels['triplets_rejected']} rejected (summaries/failures.csv)")
        checks.save()
    with timed(s, stages, "training_cache"):
        build_training_cache(s, load_triplets(s)[0], max(1, min(32, workers)))
    with timed(s, stages, "study_comparison"):
        checks = Checks(s.root, "reference")
        comparison = compare_with_study(s, checks, workers)
        checks.save()
    write_lock(s, {k: labels[k] for k in ("content_sha256", "triplets_labelled", "triplets_rejected")})
    with timed(s, stages, "review_export_and_verification"):
        out = export_package(s, comparison, workers)
    write_json(s.root / "result.json", out | {"finished_utc": utc(), "job": os.environ.get("SLURM_JOB_ID")})
    return out


def main(argv: list[str] | None = None) -> int:
    """Run one action.

    .. code-block:: python

        main(["status"])
    """
    p = argparse.ArgumentParser(prog="bragg_spotiflow.a8")
    p.add_argument("action", choices=["env", "run", "status"])
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    s = load_settings(a.config)
    if a.action == "env":
        print(json.dumps({"python": sys.executable, "implementation": implementation(s),
                          "root": str(s.root), "package": str(s.package)}, indent=2))
    elif a.action == "run":
        s.root.mkdir(parents=True, exist_ok=True)
        print(json.dumps(run(s, a.workers), indent=2))
    else:
        for name in ("labels.json", "profile.json", "result.json"):
            path = s.root / name
            print(f"{name}: {json.dumps(read_json(path), indent=1) if path.is_file() else 'not written yet'}")
        print(f"complete: {(s.package / 'COMPLETE.json').is_file()} ({s.package})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
