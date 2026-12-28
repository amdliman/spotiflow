"""The CPU preparation job: every step that must be settled before a GPU is requested, ending with the frozen protocol.

``census`` -> ``integrity`` -> ``labels`` -> ``inputs`` -> ``calibration`` -> ``schedule`` -> ``references`` ->
``protocol``. Every step writes a receipt, so a second call continues where the first one stopped. A step that finds a
conflict raises :class:`~bragg_spotiflow.round7.census.Blocked` after writing its evidence, and nothing later runs.

.. code-block:: bash

    python -m bragg_spotiflow.round7 run prepare --workers 64
"""

from __future__ import annotations

import os
import resource
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import PROJECT_ROOT, code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.prepare import environment_report
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.round7.arrays import arrays_record, prepare_inputs, prepare_labels
from bragg_spotiflow.round7.calibration import calibrate
from bragg_spotiflow.round7.census import Blocked, run_census, write_table
from bragg_spotiflow.round7.integrity import run_integrity
from bragg_spotiflow.round7.panels import spread_frames
from bragg_spotiflow.round7.predict import architecture
from bragg_spotiflow.round7.references import save_contexts
from bragg_spotiflow.round7.sampler import Schedule, make_triplets, schedule_record
from bragg_spotiflow.round7.settings import CODE, Settings, code_digest, receipt, science_sha256, utc, write_receipt

STEPS = ("census", "integrity", "labels", "inputs", "calibration", "schedule", "references", "protocol")
FROZEN_CODE = ("census", "prepare", "training", "inference")      # a change here needs a new experiment_id
PANELS = {"progress": "primary", "diagnostic": "primary", "snapshots": "primary", "training": "train"}
# Where this round differs from the defaults of the installed Spotiflow, and why.
DEVIATIONS = (
    "learning rate 1e-4 with a cosine decay to 1e-6 (package: 3e-4, reduced on plateau), as in Rounds 3 to 6",
    "effective batch 16 without random crops or augmentation (package: batch 4, crops of 512)",
    "maxima are decoded without a probability threshold and suppressed below 2 px (package: tuned threshold, 1 px)",
    "the input is the fixed logarithmic window (package: percentile normalization per image)",
    "FiLM layers on the semiangle are added to two encoder levels and the finest decoder level")


def freeze_schedule(s: Settings) -> dict[str, Any]:
    """Retained triplets with their phases, the digests of every training stream, and the fixed frame panels.

    .. code-block:: python

        freeze_schedule(s)["updates_per_fit"]
    """
    done = receipt(s, "schedule", hashes=True)
    if done is not None:
        return done["record"]
    out, cfg, t = s.layout.manifest, s.r7["panels"], s.r7["training"]
    frames = {p: pd.read_parquet(out / f"{p}.parquet") for p in ("train", "primary")}
    train = frames["train"]
    parents = train["parent_uuid"].drop_duplicates().tolist()
    kept, dropped = make_triplets(parents, int(s.v2["data"]["n_depths"]), int(t["triplet_multiple"]), cfg)
    schedule = Schedule(kept, train, t["pattern"], s.r7["experiment_id"])
    record = schedule_record(s, schedule, dropped, train)
    outputs = [write_table(out / "triplets.parquet", kept), write_table(out / "dropped_triplets.parquet", dropped)]
    bands = s.r5["evaluation"]["thickness_bands_A"]
    for name, part in PANELS.items():
        rows = spread_frames(frames[part], cfg[name]["text"], int(cfg[name]["frames"]), bands)
        table = frames[part].iloc[rows][["frame", "frame_id", "kind", "alpha_mrad", "thickness_A", "family_id"]]
        outputs.append(write_table(out / f"{name}.parquet", table))
        record[f"{name}_panel"] = {"frames": len(table), "families": int(table["family_id"].nunique()),
                                   "sha256": json_sha256(table["frame_id"].tolist())}
    write_receipt(s, "schedule", "prepare", outputs, record)
    return record


def freeze_references(s: Settings) -> dict[str, Any]:
    """Sites, pairs and scoring frames of the validation parts; they depend on no prediction.

    .. code-block:: python

        freeze_references(s)["primary"]["weak"]
    """
    done = receipt(s, "references", hashes=True)
    if done is not None:
        return done["record"]
    outputs = save_contexts(s, ("primary", "additional"))
    record = {}
    for name in ("primary", "additional"):
        sites = pd.read_parquet(s.layout.references / f"{name}_sites.parquet")
        record[name] = {"sites": len(sites), **{k: int(sites[k].sum()) for k in ("weak", "visible", "visible_weak",
                                                                                 "bright_ref", "undefined_weak")},
                        "pairs": len(pd.read_parquet(s.layout.pairs / f"{name}.parquet", columns=["a"]))}
    write_receipt(s, "references", "prepare", outputs, record)
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------------------------------------------------


def source_files() -> list[Path]:
    """Every source, configuration and job file that can influence the run.

    .. code-block:: python

        len(source_files())
    """
    patterns = ("src/bragg_spotiflow/**/*.py", "configs/*.yaml", "slurm/*round7*", "pyproject.toml")
    return sorted(p for pattern in patterns for p in PROJECT_ROOT.glob(pattern) if p.is_file())


def architecture_file(s: Settings) -> Path:
    """The cached ``config.yaml`` of the official model that fixes the layer layout; no weights are read from there.

    Raises
    ------
    Blocked
        If it is not cached. Spotiflow would otherwise download the whole official model inside a job.

    .. code-block:: python

        architecture_file(s).name        # 'config.yaml'
    """
    path = Path(s.v2["paths"]["checkpoint_cache"]) / "models" / s.v2["model"]["pretrained"][0] / "config.yaml"
    if not path.is_file():
        raise Blocked(f"the official model layout is not cached at {path}")
    return path


def protocol_identity(s: Settings) -> dict[str, Any]:
    """Everything that may not change after the first fit: science, data digests, schedule and code until inference.

    .. code-block:: python

        json_sha256(protocol_identity(s))
    """
    records = {k: receipt(s, k) for k in STEPS[:-1]}
    missing = [k for k, v in records.items() if v is None]
    if missing:
        raise Blocked(f"unfinished preparation: {', '.join(missing)}")
    data = {k: {name: meta["sha256"] for name, meta in v["outputs"].items()} for k, v in records.items()}
    return {"science_sha256": science_sha256(s), "code": {k: code_digest(k) for k in FROZEN_CODE},
            "data": {k: json_sha256(v) for k, v in data.items()}, "layout_sha256": sha256_file(architecture_file(s)),
            "schedule_sha256": records["schedule"]["record"]["schedule_sha256"]}


def freeze_protocol(s: Settings) -> dict[str, Any]:
    """Write ``protocol.json`` and a snapshot of the sources once.

    Raises
    ------
    Blocked
        If the run was frozen for another configuration, cohort or code and a fit exists.

    .. code-block:: python

        freeze_protocol(s)["identity_sha256"]
    """
    identity, path = protocol_identity(s), s.layout.root / "protocol.json"
    if path.is_file():
        old = read_json(path)
        changed = [k for k in identity if old["identity"].get(k) != identity[k]]
        if not changed and receipt(s, "protocol") is not None:
            return old
        if changed and any(s.layout.fits.glob("*/*/fit.json")):
            raise Blocked(f"the protocol was frozen for another {changed} and fits exist; use a new experiment_id")
    from spotiflow.model.config import SpotiflowModelConfig, SpotiflowTrainingConfig

    models = {k: detector_model(s, k) for k in s.r7["training"]["seeds"]}
    shapes = architecture(s, models[s.r7["training"]["seeds"][0]], "cpu")
    snapshot = s.layout.root / "source.zip"
    files = source_files()
    with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(PROJECT_ROOT))
    records = {k: receipt(s, k)["record"] for k in STEPS[:-1]}
    record = {
        "identity": identity, "identity_sha256": json_sha256(identity), "created_utc": utc(),
        "experiment_id": s.r7["experiment_id"], "dataset_version": s.r7["dataset_version"],
        "revision": code_revision(PROJECT_ROOT), "code_digests": {k: code_digest(k) for k in CODE},
        "sources": {str(f.relative_to(PROJECT_ROOT)): sha256_file(f) for f in files},
        "paths": {"root": s.layout.root, "archives": {k: s.root(k) for k in s.r7["data"]["roots"]},
                  "lattice_audit": s.layout.lattice, "archived_labels": s.a8_root},
        "science": {"round7": {k: v for k, v in s.r7.items() if k not in ("resources", "package")}, "a8_rule": s.rule,
                    "inputs": s.v2["inputs"], "loss": s.v2["loss"], "optimizer": {
                        k: s.v2["train"][k] for k in ("lr", "min_lr", "weight_decay", "betas", "effective_batch",
                                                      "microbatch", "precision", "deterministic")},
                    "suppression_px": 2.0, "max_offset_px": s.v2["decode"]["max_offset_px"],
                    "measurement": s.r5["measurement"], "evaluation": s.r5["evaluation"], "rules": s.r7["rules"]},
        "model": shapes | {"initial_state_sha256": {str(k): state_sha256(m) for k, m in models.items()},
                           "initialization": "random, generated from the seed",
                           "layout": {"file": architecture_file(s), "note": "layer counts and widths of the official "
                                      "model; its weights are never loaded"},
                           "inputs_of_the_model": ["image", "semiangle"]},
        "installed_spotiflow": {"model_defaults": vars(SpotiflowModelConfig()),
                                "training_defaults": vars(SpotiflowTrainingConfig()), "deviations": list(DEVIATIONS)},
        "cohort": {"counts": records["census"]["counts"], "exclusion": records["census"]["exclusion"],
                   "parts": records["labels"]["parts"], "label_arrays": arrays_record(s)},
        "schedule": records["schedule"], "calibration": records["calibration"]["angles"],
        "cutoffs": records["integrity"]["cutoffs"], "environment": environment_report(s.v2),
        "units": {"positions": "detector pixels, row then column, origin (128, 128)", "pixel_inv_A": s.v2["data"][
            "dq_inv_A"], "thickness": "angstrom", "angles": "mrad", "intensity": "fraction of the incident beam"},
        "statements": [
            "Validation families were seen in earlier rounds; the result is developmental.",
            "The archive category of a view (zone or free) is known, its written crystal axes are not.",
            "The confidence is a ranking score, not a calibrated probability."]}
    write_json(path, record)
    write_receipt(s, "protocol", "prepare", [path, snapshot], {"identity_sha256": record["identity_sha256"]})
    return record


def verify_protocol(s: Settings, hashes: bool = False) -> dict[str, Any]:
    """The frozen protocol, after comparing it with the present configuration, data and code.

    Raises
    ------
    Blocked
        If it is missing or anything it covers changed.

    .. code-block:: python

        verify_protocol(s)["identity_sha256"]
    """
    if receipt(s, "protocol", hashes=hashes) is None:
        raise Blocked("the protocol is missing or stale; run the preparation first")
    record = read_json(s.layout.root / "protocol.json")
    now = protocol_identity(s)
    changed = [k for k in now if record["identity"].get(k) != now[k]]
    if changed or json_sha256(record["identity"]) != record["identity_sha256"]:
        raise Blocked(f"the run differs from its protocol in {changed or 'its own digest'}")
    return record


# ---------------------------------------------------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------------------------------------------------


def run_prepare(s: Settings, workers: int) -> dict[str, Any]:
    """Run all unfinished steps in order; the timings go to ``accounting/prepare.jsonl``.

    .. code-block:: python

        run_prepare(load_settings(), workers=64)["seconds"]
    """
    actions = {"census": lambda: run_census(s, min(workers, 32)), "integrity": lambda: run_integrity(s, workers),
               "labels": lambda: prepare_labels(s, workers), "inputs": lambda: prepare_inputs(s, min(workers, 32)),
               "calibration": lambda: calibrate(s, workers), "schedule": lambda: freeze_schedule(s),
               "references": lambda: freeze_references(s), "protocol": lambda: freeze_protocol(s)}
    seconds = {}
    for name in STEPS:
        start = time.time()
        actions[name]()
        seconds[name] = round(time.time() - start, 1)
        print(f"[{utc()}] {name}: {seconds[name]:.1f} s", flush=True)
        log_step(s, "prepare", name, seconds[name])
    return {"seconds": seconds, "protocol": verify_protocol(s)["identity_sha256"]}


def log_step(s: Settings, stage: str, name: str, seconds: float, **more: Any) -> None:
    """Append time and memory of a finished step to the accounting files.

    .. code-block:: python

        log_step(s, "post", "bootstrap", 41.2)
    """
    s.layout.accounting.mkdir(parents=True, exist_ok=True)
    peak = [resource.getrusage(w).ru_maxrss * 1024 for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    cpu = [sum(resource.getrusage(w)[:2]) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    row = {"utc": utc(), "step": name, "seconds": seconds, "job": os.environ.get("SLURM_JOB_ID"),
           "largest_process_bytes": int(max(peak)), "cpu_seconds_so_far": round(float(np.sum(cpu)), 1), **more}
    with open(s.layout.accounting / f"{stage}.jsonl", "a") as fh:
        fh.write(json_line(row))


def json_line(row: dict[str, Any]) -> str:
    """One line of canonical JSON.

    .. code-block:: python

        json_line({"a": 1})        # '{"a":1}\\n'
    """
    from bragg_spotiflow.config import canonical_json

    return canonical_json(row) + "\n"


__all__ = ["DEVIATIONS", "STEPS", "architecture_file", "freeze_protocol", "freeze_references", "freeze_schedule",
           "json_line", "log_step", "protocol_identity", "run_prepare", "source_files", "verify_protocol"]
