"""The CPU job before the GPU: every step that must be settled first, ending with the frozen protocol.

Every step writes a receipt, so a repeated call continues where the last one stopped. A conflict raises
:class:`~bragg_spotiflow.round7.census.Blocked` after its evidence was written, and nothing later runs. The
confirmation repeats only the steps that concern its own frames; scales, queries and FCU-Net route come from Run 1.

.. code-block:: python

    run_prepare(load_study(), workers=128)["protocol"][:12]
"""

from __future__ import annotations

import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from bragg_spotiflow.config import PROJECT_ROOT, code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.model import state_sha256, stream_seed
from bragg_spotiflow.prepare import environment_report
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated.arrays import prepare_inputs, prepare_labels
from bragg_spotiflow.rotated.calibration import calibrate, measure_references
from bragg_spotiflow.rotated.capacity import freeze_capacity, freeze_schedule
from bragg_spotiflow.rotated.census import run_census
from bragg_spotiflow.rotated.frozen import verify_frozen
from bragg_spotiflow.rotated.guard import authorized
from bragg_spotiflow.rotated.integrity import run_integrity
from bragg_spotiflow.rotated.settings import ONE_SEED, Study, code_digest, receipt, science_sha256, utc, write_receipt
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.prepare import architecture_file, log_step

STEPS = {"compare": ("census", "integrity", "labels", "inputs", "calibration", "references", "capacity", "schedule",
                     "fcunet-reference", "fcunet-planes"),
         "confirm": ("census", "integrity", "labels", "inputs", "references", "fcunet-planes")}
# A change of this code after the first fit needs a new experiment.
FROZEN_CODE = ("census", "prepare", "schedule", "training", "inference", "fcunet", "support")
LARGE = ("labels", "inputs", "fcunet-planes")                                # hashed again beside the GPU work
DEVIATIONS = ("DiffuDETR and DiffuDINO predict boxes; these are point-detector adaptations of their main ideas",
              "the three center detectors start from a Spotiflow trained on this data, not from random weights",
              "the four systems share their first passes, so they show what switching is worth then",
              ("after the fork all four systems train the flow with one common loss that weights pixels by the "
               "target heatmap; the native Spotiflow loss also weights them by its predicted heatmap, so the matched "
               "Spotiflow differs from that of earlier rounds in this term"))


def protocol_identity(s: Study) -> dict[str, Any]:
    """Everything that may not change after the first fit: science, data digests, schedule and code until inference.

    .. code-block:: python

        json_sha256(protocol_identity(s))
    """
    records = {k: receipt(s, k) for k in STEPS[s.mode]}
    missing = [k for k, v in records.items() if v is None]
    if missing:
        raise Blocked(f"unfinished preparation: {', '.join(missing)}")
    out = {"science_sha256": science_sha256(s), "code": {k: code_digest(k) for k in FROZEN_CODE},
           "data": {k: json_sha256({n: m["sha256"] for n, m in v["outputs"].items()}) for k, v in records.items()},
           "layout_sha256": sha256_file(architecture_file(s))}
    if s.mode == "compare":
        return out | {"schedule_sha256": records["schedule"]["record"]["schedule_sha256"]}
    permission = authorized(s)
    return out | {"frozen_run_1": permission["manifest_sha256"], "authorization_sha256": permission["sha256"]}


def source_files() -> list[Path]:
    """Every source, configuration and job file that can influence the run.

    .. code-block:: python

        len(source_files())
    """
    patterns = ("src/bragg_spotiflow/**/*.py", "configs/*.yaml", "slurm/*rotated*", "pyproject.toml")
    return sorted(p for pattern in patterns for p in PROJECT_ROOT.glob(pattern) if p.is_file())


def random_streams(s: Study) -> list[dict[str, Any]]:
    """Every named random stream of the training with its resolved identity and the 64-bit seed of one example key.

    The name of an experiment enters most of them, so a new name also changes frame order, new decoder weights and
    noise. The U-Net keeps the names of the earlier rounds and with them its old random start.

    .. code-block:: python

        random_streams(s)[0]["example_seed"]
    """
    train, primary = (pd.read_parquet(s.layout.manifest / f"{k}.parquet", columns=["frame_id"])["frame_id"].iloc[0]
                      for k in ("train", "primary"))
    own = s.cfg["experiment_id"]
    rows = [("initial weights of the U-Net", s.v2["experiment_id"], "init", "name of the start", ("random",)),
            ("initial weights of the angle input", s.r4["experiment_id"], "module", "name of the part", ("angle_mlp",)),
            ("initial weights of the query decoders", own, "set", "name of the part, not of the system", ("enter",)),
            ("order of the frames", own, "slot-order", "pass, counted from the first shared one", (0,)),
            ("noise on the centers in training", own, "center-noise", "update of the fit, frame", (0, train)),
            ("contrastive pairs", own, "contrastive", "update of the fit, frame", (0, train)),
            ("random starts at inference", own, "start-centers", "frame, draw", (primary, 0))]
    return [{"use": use, "experiment_id": name, "seed": s.seed, "stream": stream, "key": key,
             "example_key": list(example), "example_seed": stream_seed(name, s.seed, stream, *example)}
            for use, name, stream, key, example in rows]


def freeze_protocol(s: Study) -> dict[str, Any]:
    """Write ``protocol.json`` and a snapshot of the sources once.

    Raises
    ------
    Blocked
        If the run was frozen for other data or code and a result of the GPU exists.

    .. code-block:: python

        freeze_protocol(s)["identity_sha256"]
    """
    identity, path = protocol_identity(s), s.layout.root / "protocol.json"
    if path.is_file():
        old = read_json(path)
        changed = [k for k in identity if old["identity"].get(k) != identity[k]]
        if not changed and receipt(s, "protocol") is not None:
            return old
        if changed and (any(s.layout.fits.glob("*/*/fit.json")) or any(s.layout.proposals.glob("*.parquet"))):
            raise Blocked(f"the protocol was frozen for another {changed} and GPU results exist; use a new "
                          "experiment_id")
    snapshot, files = s.layout.root / "source.zip", source_files()
    with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(PROJECT_ROOT))
    records = {k: receipt(s, k)["record"] for k in STEPS[s.mode]}
    record = {
        "identity": identity, "identity_sha256": json_sha256(identity), "created_utc": utc(), "mode": s.mode,
        "experiment_id": s.cfg["experiment_id"], "revision": code_revision(PROJECT_ROOT),
        "code_digests": {k: code_digest(k) for k in FROZEN_CODE},
        "sources": {str(f.relative_to(PROJECT_ROOT)): sha256_file(f) for f in files},
        "study": {k: v for k, v in s.cfg.items() if k not in ("resources", "package")},
        "science": {"a8_rule": s.rule, "inputs": s.v2["inputs"], "loss": s.v2["loss"], "optimizer": {
            k: s.v2["train"][k] for k in ("lr", "min_lr", "weight_decay", "betas", "effective_batch", "microbatch",
                                          "precision", "deterministic")},
            "measurement": s.r5["measurement"], "evaluation": s.r5["evaluation"]},
        "cohort": {k: records["census"][k] for k in ("usable", "exclusion", "rejected_unrotated_folders")}
        | {"parts": records["labels"]["parts"]}, "environment": environment_report(s.v2),
        "statements": [*DEVIATIONS, ONE_SEED,
                       "Validation families were seen in earlier rounds; Run 1 is exploratory.",
                       "The confidence is a ranking score, not a calibrated probability."]}
    if s.mode == "compare":
        record |= {"random_streams": random_streams(s),
                   "initial_state_sha256": {str(k): state_sha256(detector_model(s, k)) for k in s.seeds},
                   "initialization": "random, generated from the seed; no earlier checkpoint is read"}
    write_json(path, record)
    write_receipt(s, "protocol", "prepare", [path, snapshot], {"identity_sha256": record["identity_sha256"]},
                  after=list(STEPS[s.mode]))
    return record


def verify_protocol(s: Study) -> dict[str, Any]:
    """The frozen protocol, after comparing it with the present configuration, data records and code.

    The small outputs of the preparation are hashed again; :func:`altered` does the same for the large arrays.

    Raises
    ------
    Blocked
        If it is missing or anything it covers changed.

    .. code-block:: python

        verify_protocol(s)["identity_sha256"]
    """
    if receipt(s, "protocol", hashes=True) is None:
        raise Blocked("the protocol is missing or stale; run the preparation first")
    record, now = read_json(s.layout.root / "protocol.json"), protocol_identity(s)
    changed = [k for k in now if record["identity"].get(k) != now[k]]
    if changed or json_sha256(record["identity"]) != record["identity_sha256"]:
        raise Blocked(f"the run differs from its protocol in {changed or 'its own digest'}")
    small = [k for k in STEPS[s.mode] if k not in LARGE and receipt(s, k, hashes=True) is None]
    if small:
        raise Blocked(f"outputs of {', '.join(small)} changed on disk")
    return record


def altered(s: Study) -> list[str]:
    """Steps whose large arrays no longer have their recorded hashes; reading them also warms the file cache.

    .. code-block:: python

        altered(s)        # []
    """
    return [k for k in LARGE if receipt(s, k, hashes=True) is None]


def run_prepare(s: Study, workers: int) -> dict[str, Any]:
    """Run all unfinished steps in order; their times go to ``accounting/prepare.jsonl``.

    A confirmation starts only if the frozen Run 1 is unchanged and authorized.

    .. code-block:: python

        run_prepare(load_study(), workers=128)["seconds"]
    """
    def reference() -> None:
        with ProcessPoolExecutor(workers) as pool:
            F.prepare(s, workers, pool)

    actions = {"census": lambda: run_census(s, min(workers, 32)), "integrity": lambda: run_integrity(s, workers),
               "labels": lambda: prepare_labels(s, workers), "inputs": lambda: prepare_inputs(s, min(workers, 64)),
               "calibration": lambda: calibrate(s, workers), "references": lambda: measure_references(s, workers),
               "capacity": lambda: freeze_capacity(s, workers), "schedule": lambda: freeze_schedule(s),
               "fcunet-reference": reference, "fcunet-planes": lambda: F.prepare_planes(s, min(workers, 32)),
               "protocol": lambda: freeze_protocol(s)}
    if s.mode == "confirm":
        verify_frozen(s)
    seconds = {}
    for name in (*STEPS[s.mode], "protocol"):
        start = time.time()
        actions[name]()
        seconds[name] = round(time.time() - start, 1)
        print(f"[{utc()}] {name}: {seconds[name]:.1f} s", flush=True)
        log_step(s, "prepare", name, seconds[name])
    return {"seconds": seconds, "protocol": verify_protocol(s)["identity_sha256"]}


__all__ = ["DEVIATIONS", "FROZEN_CODE", "LARGE", "STEPS", "altered", "freeze_protocol", "protocol_identity",
           "random_streams", "run_prepare", "source_files", "verify_protocol"]
