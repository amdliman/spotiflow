"""The stages of the workflow, in the order of the job chain, and what is still to be done.

=================  ====  =============================================================================================
stage              node  work
=================  ====  =============================================================================================
``checks``         CPU   verify manifest, inputs and A8 caches; strength scale; diagnosis before training
``calibrate``      GPU   update time, gradient comparison, one common number of epochs (``plan.json``)
``train-s0/-s1``   GPU   E4, E5 and E6 of one seed, then their validation maxima
``validate``       CPU   score the Spotiflow settings on validation (needs nothing from FCU-Net)
``fcunet-prepare`` CPU   archive, provenance, released model on the fixed panel
``fcunet``         GPU   acceptance of the port; validation maps and maxima
``lock``           CPU   score FCU-Net on validation, choose both systems, write the shared lock
``test``           GPU   test inference of both systems and the timing comparison
``final``          CPU   test labels, locked scoring, paired bootstrap, examples, figures, export
=================  ====  =============================================================================================

Every stage reuses finished, verified outputs, so repeating it is safe. A stage writes ``stages/<name>.json`` last.

.. code-block:: python

    pending(s)            # ['lock', 'test', 'final']
"""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round3.settings import ARMS, Settings, package_digest, round3_sha256, utc

CPU_STAGES = ("checks", "validate", "fcunet-prepare", "lock", "final")


def stage_names(s: Settings) -> list[str]:
    """All stages in chain order.

    .. code-block:: python

        stage_names(s)[2:4]   # ['train-s0', 'train-s1']
    """
    return ["checks", "calibrate", *(f"train-s{k}" for k in s.r3["seeds"]), "validate", "fcunet-prepare", "fcunet",
            "lock", "test", "final"]


def mark(s: Settings, name: str, **extra: Any) -> dict[str, Any]:
    """Record a finished stage.

    .. code-block:: python

        mark(s, "validate", pipelines=12)
    """
    record = {"stage": name, "utc": utc(), "round3_sha256": round3_sha256(s), "host": socket.gethostname(),
              "job": os.environ.get("SLURM_JOB_ID"), "code": code_revision(s.layout.project), **extra}
    write_json(s.layout.root / "stages" / f"{name}.json", record)
    return record


def pending(s: Settings) -> list[str]:
    """Stages without a record for the current configuration.

    .. code-block:: python

        pending(s)
    """
    out = []
    for name in stage_names(s):
        path = s.layout.root / "stages" / f"{name}.json"
        if not path.is_file() or read_json(path)["round3_sha256"] != round3_sha256(s):
            out.append(name)
    return out


def checks(s: Settings, workers: int) -> dict[str, Any]:
    """Verify all inputs, fit the strength scale on training labels and run the diagnosis of missed peaks.

    .. code-block:: python

        checks(s, 32)["caches"]["train"]["peaks"]
    """
    from bragg_spotiflow.inputs import open_inputs
    from bragg_spotiflow.round2.training import atomic_parquet
    from bragg_spotiflow.round3.diagnosis import run_diagnosis
    from bragg_spotiflow.round3.frames import load_labels, load_manifest, split_frames, verify_cache
    from bragg_spotiflow.round3.training import fit_strength_scale
    from bragg_spotiflow.train import decode_pool

    manifest = load_manifest(s)
    record: dict[str, Any] = {"split": read_json(s.layout.split_record), "frames": {}, "caches": {}}
    for split in ("train", "validation"):
        frames = split_frames(manifest, split)
        cache = verify_cache(s, split, frames)
        inputs = open_inputs(s.layout, split, frames)
        labels = load_labels(s, split, frames)
        per_frame = np.bincount(labels.references["frame"], minlength=len(frames))
        record["caches"][split] = {k: cache[k] for k in ("frames", "frames_with_labels", "peaks", "unresolved",
                                                         "label_sha256", "labels_content_sha256")}
        record["frames"][split] = {"inputs_shape": list(inputs.shape), "families": int(frames["family_id"].nunique()),
                                   "frames_without_peaks": int((per_frame == 0).sum()),
                                   "median_peaks": float(np.median(per_frame))}
        if split == "train":
            write_json(s.layout.root / "strength_scale.json", fit_strength_scale(labels))
    record["frames"]["withheld"] = {"frames": int((~manifest["split"].isin(
        ["train", "validation", "test"])).sum()), "opened": False}
    folder = s.layout.root / "diagnosis"
    code = package_digest("round3/diagnosis.py", "round3/maxima.py", "round3/scoring.py", "round3/predict.py")
    done = folder / "diagnosis.json"
    if not done.is_file() or read_json(done)["identity"] != [round3_sha256(s), code]:
        folder.mkdir(parents=True, exist_ok=True)
        with decode_pool(workers) as pool:
            out = run_diagnosis(s, "cpu", pool)
        for name in ("synthetic", "stages", "pairs"):
            out[name].to_csv(folder / f"{name}.csv", index=False)
        atomic_parquet(out["e1_maxima"], folder / "e1_maxima.parquet")
        write_json(done, {"identity": [round3_sha256(s), code], "utc": utc(), "e1": out["e1_record"]})
    write_json(s.layout.root / "checks.json", record)
    return mark(s, "checks", **record["frames"])


def validate_spotiflow(s: Settings, workers: int) -> dict[str, Any]:
    """Score every Spotiflow fit and NMS radius on validation; independent of the comparator.

    .. code-block:: python

        validate_spotiflow(s, 48)
    """
    from bragg_spotiflow.round3.evaluation import spotiflow_systems, validate
    from bragg_spotiflow.train import decode_pool

    with decode_pool(workers) as pool:
        rows = validate(s, spotiflow_systems(s), pool)
    return mark(s, "validate", pipelines=len(rows))


def lock_stage(s: Settings, workers: int, cpus: int) -> dict[str, Any]:
    """Finish the comparator on validation, choose both systems and write the shared lock.

    .. code-block:: python

        lock_stage(s, 48, 128)
    """
    from bragg_spotiflow.round3 import fcunet
    from bragg_spotiflow.round3.evaluation import spotiflow_systems, validate, write_lock
    from bragg_spotiflow.train import decode_pool

    with decode_pool(workers) as pool:
        if not s.layout.lock_path.is_file():
            fcunet.ensure(s, "validation", cpus, pool)
            validate(s, [*spotiflow_systems(s), "FCUNet"], pool)
        lock = write_lock(s)
    return mark(s, "lock", selected=lock["content"]["selected"], lock=lock["content_sha256"])


def timing_frames(s: Settings) -> pd.DataFrame:
    """Validation frames of the timing comparison, equal per angle, by ID hash.

    .. code-block:: python

        timing_frames(s)["alpha_mrad"].value_counts()
    """
    from bragg_spotiflow.round3.frames import hashed, load_manifest, split_frames

    frames = split_frames(load_manifest(s), "validation")
    key = hashed(frames["frame_id"], "round3-timing")
    n = int(s.r3["timing"]["frames"])
    order = frames.assign(key=key).sort_values("key").groupby("alpha_mrad").head(-(-n // 3))
    return order.sort_values("key").head(n).drop(columns="key").reset_index(drop=True)


def test_inference(s: Settings, device: str, workers: int) -> dict[str, Any]:
    """Test maxima of all six fits and of FCU-Net, FCU-Net maps of the training examples, and the timing comparison.

    .. code-block:: python

        test_inference(s, "cuda", 16)
    """
    from bragg_spotiflow.inputs import open_inputs
    from bragg_spotiflow.round3 import fcunet
    from bragg_spotiflow.round3.evaluation import verify_lock
    from bragg_spotiflow.round3.frames import load_manifest, split_frames
    from bragg_spotiflow.round3.plan import final_checkpoint, infer_split
    from bragg_spotiflow.round3.predict import load_checkpoint
    from bragg_spotiflow.train import decode_pool

    lock = verify_lock(s)["content"]
    frames = split_frames(load_manifest(s), "test")
    inputs = open_inputs(s.layout, "test", frames)
    with decode_pool(workers) as pool:
        for arm in ARMS:
            for seed in s.r3["seeds"]:
                infer_split(s, arm, seed, "test", inputs, frames, device, pool)
        if fcunet.route(s) == "gpu":
            fcunet.infer(s, "test", device, pool)
            fcunet.training_examples(s, device, pool)
    path = s.layout.root / "timing.json"
    identity = [lock["selected"]["arm"], lock["checkpoints"], package_digest("round3/fcunet.py", "round3/predict.py")]
    if not path.is_file() or read_json(path)["identity"] != identity:
        name = f"{lock['selected']['arm']}-s{s.r3['seeds'][0]}"
        model = load_checkpoint(s, final_checkpoint(s, lock["selected"]["arm"], s.r3["seeds"][0])[0], device)
        some = timing_frames(s)
        record = fcunet.benchmark_timing(s, {name: model}, some, device, (1, len(some)), s.r3["timing"]["rounds"])
        write_json(path, {"identity": identity, "utc": utc(),
                          "frame_ids_sha256": json_sha256(some["frame_id"].tolist()),
                          "fcunet_route": fcunet.route(s), "job": os.environ.get("SLURM_JOB_ID"), **record})
    return mark(s, "test")


def final(s: Settings, workers: int, cpus: int) -> dict[str, Any]:
    """Everything after the test inference: labels, locked scoring, contrasts, examples, figures and export.

    .. code-block:: python

        final(s, 48, 128)["win"]
    """
    import torch

    from bragg_spotiflow.round3 import fcunet
    from bragg_spotiflow.round3.evaluation import compare, score_locked, verify_lock
    from bragg_spotiflow.round3.examples import build_examples
    from bragg_spotiflow.round3.export import export
    from bragg_spotiflow.round3.test_labels import build_test_labels
    from bragg_spotiflow.train import decode_pool

    # The dense example maps are computed in this process, everything else in the workers.
    torch.set_num_threads(max(1, cpus // 2))
    start, seconds = time.time(), {}

    def lap(name: str) -> None:
        seconds[name] = round(time.time() - start - sum(seconds.values()), 1)

    verify_lock(s)
    build_test_labels(s, workers)
    lap("test_labels")
    with decode_pool(workers) as pool:
        fcunet.ensure(s, "test", cpus, pool)
        fcunet.training_examples(s, "cpu", pool)
        lap("fcunet_cpu")
        for split in ("validation", "test"):
            score_locked(s, split, pool)
            lap(f"score_{split}")
        result = compare(s, "test")
        lap("contrasts")
        build_examples(s, pool)
        lap("examples")
    package = export(s)
    lap("export")
    return mark(s, "final", win=result["verdict"]["win"], package=package, seconds=seconds)


def summary(s: Settings) -> dict[str, Any]:
    """State of the run for ``status``: stages, GPU hours, fits, selection and verdict as far as they exist.

    .. code-block:: python

        summary(s)["pending"]
    """
    from bragg_spotiflow.round3.plan import gpu_ceiling, ledger_seconds

    root = s.layout.root
    names = ["calibration", *(f"train-s{k}" for k in s.r3["seeds"]), "fcunet", "test"]
    out: dict[str, Any] = {"run": str(root), "pending": pending(s), "gpu_hours": {
        n: round(ledger_seconds(s, n) / 3600, 3) for n in names}, "training_ceiling_gpu_hours": gpu_ceiling(s)}
    if s.layout.plan_path.is_file():
        plan = read_json(s.layout.plan_path)
        out["plan"] = {k: plan[k] for k in ("epochs", "updates", "predicted_gpu_hours")}
    out["fits"] = {p.parent.name: {k: r.get(k) for k in ("status", "reason", "update")} for name in (
        "status.json", "done.json") for p in sorted(s.layout.fits.glob(f"*/{name}")) for r in [read_json(p)]}
    for name, path in (("fcunet", s.layout.fcunet / "acceptance.json"), ("lock", s.layout.lock_path),
                       ("result", root / "evaluation" / "test" / "comparison" / "comparison.json")):
        if path.is_file():
            r = read_json(path)
            out[name] = {"fcunet": lambda r=r: {k: r[k] for k in ("route", "failed")},
                         "lock": lambda r=r: r["content"]["selected"],
                         "result": lambda r=r: r["verdict"]}[name]()
    if (root / "plan_infeasible.json").is_file():
        out["infeasible"] = read_json(root / "plan_infeasible.json")["message"]
    package = s.package / "SHA256SUMS"
    if package.is_file():
        out["package"] = {"path": str(s.package), "sha256sums": sha256_file(package)}
    return out


def existing(s: Settings, names: Sequence[str]) -> bool:
    """Whether all named stages are finished.

    .. code-block:: python

        existing(s, ["checks", "calibrate"])
    """
    return not set(names) & set(pending(s))
