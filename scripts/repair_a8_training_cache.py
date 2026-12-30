"""Rebuild the damaged A8 label cache of the training split from the intact label tables (maintenance, CPU only).

The cache was overwritten by a test on 2026-12-29 (``reports/sf-bragg-rotated-preflight/a8_cache_incident.md``). This
script belongs to no study: no launcher, test or training step calls it. It reads the training label tables and masks of
the A8 run and the frame manifest, and no diffraction pattern. A new cache is staged in its own folder beside the A8
run. It takes the place of the damaged one only if all arrays have the hashes that two older records hold; the damaged
folder is kept under a new name and comes back if a later check fails.

.. code-block:: bash

    python scripts/repair_a8_training_cache.py check      # state and records, writes nothing
    python scripts/repair_a8_training_cache.py stage      # build and verify the new cache in its own folder
    python scripts/repair_a8_training_cache.py install    # verify again, switch, verify the installed cache
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.a8.settings import Settings, load_settings
from bragg_spotiflow.a8.training_cache import ARRAYS, build_split
from bragg_spotiflow.config import PROJECT_ROOT, read_json, sha256_file, write_json
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.round3.frames import load_manifest, split_frames, verify_cache
from bragg_spotiflow.round3.settings import load_settings as load_round3

SPLIT = "train"
STAGE, BACKUP = "sf-bragg-a8-repair-20261229", "train.damaged-20261229T152500"
# The damaged state as the incident report describes it (first digits of the hashes).
DAMAGED = {"angle_index": "6db40d4c4c8f3084", "geometry_bits": "4f15aaf618fe97e3", "has_labels": "b662ef733293e4d8",
           "ignore_bits": "1a1f385118928e6d", "peak_offsets": "1e739dec84d666d4", "peak_rc": "86dd13fbd7cdb900",
           "peak_strength": "14a051ec2fa58195", "peak_z": "d0bbb777ec5e0f91",
           "unresolved_offsets": "33c95efac506fc36", "unresolved_rc": "52603c65f3ca4c72",
           "unresolved_reason": "aa6afeeb0760fd6e"}
TYPES = {"peak_offsets": "int64", "peak_rc": "float32", "peak_strength": "float32", "peak_z": "float32",
         "unresolved_offsets": "int64", "unresolved_rc": "float32", "unresolved_reason": "int8",
         "ignore_bits": "uint8", "geometry_bits": "uint8", "angle_index": "int8", "has_labels": "bool"}


def digests(folder: Path) -> dict[str, str]:
    """SHA-256 of the eleven arrays."""
    return {k: sha256_file(folder / f"{k}.npy") for k in ARRAYS}


def expected() -> dict[str, Any]:
    """The record of the original cache; both historical sources must agree on everything they share."""
    reports = PROJECT_ROOT / "reports"
    a8 = read_json(reports / "sf-bragg-a8/visual_review_data/manifest.json")["run"]["training_cache"][SPLIT]
    round4 = read_json(reports / "sf-bragg-round4-short/metadata/data_checks.json")["label_caches"][SPLIT]
    if set(a8["sha256"]) != set(ARRAYS) or any(round4[k] != v for k, v in a8.items()):
        raise SystemExit("the two historical records disagree")
    return round4


def state(s: Settings) -> str:
    """``intact``, ``damaged`` as reported, or ``unknown``."""
    folder = s.root / "training_cache" / SPLIT
    if sorted(p.name for p in folder.iterdir()) != sorted(["cache.json", *(f"{k}.npy" for k in ARRAYS)]):
        return "unknown"
    found = digests(folder)
    if found == expected()["sha256"]:
        return "intact"
    return "damaged" if all(found[k].startswith(v) for k, v in DAMAGED.items()) else "unknown"


def writers(s: Settings) -> list[str]:
    """Own jobs and other own processes with this project's code, and changes in the folder within a minute."""
    jobs = subprocess.run(["squeue", "--me", "-h", "-o", "%i %j"], capture_output=True, text=True, check=True)
    rows = subprocess.run(["ps", "-u", str(Path.home().owner()), "-o", "pid=,args="], capture_output=True, text=True,
                          check=True).stdout.splitlines()
    busy = [r.strip()[:120] for r in rows if "bragg_spotiflow" in r and "python" in r.split()[1]]
    fresh = [p.name for p in (s.root / "training_cache" / SPLIT).iterdir() if time.time() - p.stat().st_mtime < 60]
    return [*jobs.stdout.split("\n")[:-1], *busy, *fresh]


def verify(root: Path) -> dict[str, Any]:
    """All checks of a cache below ``root``: hashes, order, counts, shapes, types, record, and the verifier of Round 3.

    The label digest alone missed the damage, so identity of the frames, counts and arrays are compared one by one.
    """
    want, folder = expected(), root / "training_cache" / SPLIT
    record, checks = read_json(folder / "cache.json"), {}
    r3 = load_round3()
    frames = split_frames(load_manifest(r3), SPLIT)
    n, peaks, unresolved = want["frames"], want["peaks"], want["unresolved"]
    shapes = {"peak_offsets": (n + 1,), "peak_rc": (peaks, 2), "peak_strength": (peaks,), "peak_z": (peaks,),
              "unresolved_offsets": (n + 1,), "unresolved_rc": (unresolved, 2), "unresolved_reason": (unresolved,),
              "ignore_bits": (n, 256, 32), "geometry_bits": (3, 256, 32), "angle_index": (n,), "has_labels": (n,)}
    arrays = {k: np.load(folder / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
    found = digests(folder)
    checks["counts_as_reported"] = (n, peaks, unresolved) == (52350, 31145433, 7485952)
    checks |= {f"sha256_{k}": found[k] == want["sha256"][k] for k in ARRAYS}
    checks["shapes"] = all(arrays[k].shape == v for k, v in shapes.items())
    checks["dtypes"] = all(str(arrays[k].dtype) == v for k, v in TYPES.items())
    checks["frame_order"] = frame_order_sha256(frames) == want["frame_order_sha256"] and len(frames) == n
    checks["offsets"] = all(arrays[f"{k}_offsets"][0] == 0 and arrays[f"{k}_offsets"][-1] == m and
                            bool((np.diff(arrays[f"{k}_offsets"]) >= 0).all())
                            for k, m in (("peak", peaks), ("unresolved", unresolved)))
    checks["angles"] = np.array_equal(np.array([1, 2, 4])[arrays["angle_index"]], frames["alpha_mrad"])
    checks["every_frame_labelled"] = bool(arrays["has_labels"].all())
    # The bytes of the old record were never hashed, so the new one is compared field by field.
    checks["record"] = record == want | {"split": SPLIT}
    checks["round3_verifier"] = verify_cache(dataclasses.replace(r3, a8_root=root), SPLIT, frames) == record
    return {"passed": all(checks.values()), "checks": checks, "cache_json_sha256": sha256_file(folder / "cache.json")}


def stage(s: Settings, root: Path) -> dict[str, Any]:
    """Build the cache below ``root`` from links to the finished label files."""
    if state(s) != "damaged":
        raise SystemExit(f"the cache is {state(s)}, not damaged as reported; nothing was staged")
    root.mkdir()                                                          # refuses an earlier stage
    for name in ("sites", "ignore"):
        (root / name).symlink_to(s.root / name)
    shutil.copy2(s.root / "labels.json", root / "labels.json")
    frames = split_frames(load_manifest(load_round3()), SPLIT)
    table = pd.read_parquet(s.root / "tables" / "frames.parquet", filters=[("split", "==", SPLIT)])
    start = time.time()
    record = build_split(dataclasses.replace(s, root=root), SPLIT, frames, table, threads=8)
    return {"build_seconds": round(time.time() - start, 1), "frames": record["frames"], **verify(root)}


def install(s: Settings, root: Path) -> dict[str, Any]:
    """Switch the verified cache in, keep the damaged one, and restore it if the check afterwards fails."""
    if state(s) != "damaged" or (busy := writers(s)):
        raise SystemExit(f"not switched: the cache is {state(s)}; in use by {busy if state(s) == 'damaged' else '-'}")
    if not (before := verify(root))["passed"]:
        raise SystemExit(f"not switched: the staged cache differs {before}")
    caches = s.root / "training_cache"
    live, backup, new = caches / SPLIT, caches / BACKUP, root / "training_cache" / SPLIT
    if backup.exists():
        raise SystemExit("not switched: a backup exists already")
    live.rename(backup)
    try:
        new.rename(live)
        after = verify(s.root)
        if not after["passed"]:
            raise RuntimeError(f"the installed cache differs {after}")
    except BaseException:
        if live.exists():
            live.rename(new)
        backup.rename(live)
        raise
    return {"before": before, "after": after, "backup": str(backup)}


def main() -> int:
    """Run one step and add its outcome to the private log beside the staged cache."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("check", "stage", "install"))
    step = parser.parse_args().step
    s = load_settings()
    root = s.root.parent / STAGE
    steps: dict[str, Callable[[], dict[str, Any]]] = {
        "check": lambda: {"state": state(s), "in_use": writers(s), "expected": expected()["frames"]},
        "stage": lambda: stage(s, root), "install": lambda: install(s, root)}
    outcome = steps[step]()
    print(json.dumps(outcome, indent=1))
    if step != "check":
        log = root / "maintenance_log.json"
        write_json(log, [*(read_json(log) if log.is_file() else []),
                         {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": step, **outcome}])
    return 0 if step == "check" or outcome.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
