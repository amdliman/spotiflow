"""The CPU work before the GPU: guarded data, measurements, the frame order of every pass and the frozen protocol.

Census, integrity scan, A8 labels, input windows and brightness scales are the functions of the rotated study on this
study's own output tree. Every step writes a receipt, so a repeated call goes on where the last one stopped. Counts and
frame orders must equal those of the rotated protocol; a difference stops the study and never changes the cohort.

.. code-block:: python

    run_prepare(load_study(), workers=128)["protocol"][:12]
"""

from __future__ import annotations

import time
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import PROJECT_ROOT, code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small.candidates import keep_candidates
from bragg_spotiflow.hr_small.models import build_model, identity, parameter_rows
from bragg_spotiflow.hr_small.settings import (
    KINDS,
    LEVELS,
    ONE_SEED,
    SEEN,
    SYSTEMS,
    HRStudy,
    code_digest,
    receipt,
    science_sha256,
    utc,
    write_receipt,
)
from bragg_spotiflow.prepare import environment_report
from bragg_spotiflow.rotated.arrays import check_expected, load_part, prepare_inputs, prepare_labels, spread
from bragg_spotiflow.rotated.calibration import calibrate, measure_references
from bragg_spotiflow.rotated.census import run_census
from bragg_spotiflow.rotated.fcunet import read_planes
from bragg_spotiflow.rotated.integrity import run_integrity
from bragg_spotiflow.rotated.sampler import SiblingSchedule
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.integrity import stable_key
from bragg_spotiflow.round7.prepare import architecture_file, log_step
from bragg_spotiflow.round7.sampler import make_triplets

STEPS = ("census", "integrity", "labels", "inputs", "calibration", "references", "schedule", "normalization",
         "candidates", "planes")
# A change of this code after the first fit needs a new experiment.
FROZEN_CODE = ("census", "prepare", "hr-prepare", "hr-schedule", "hr-training", "hr-inference")
LARGE = ("labels", "inputs", "planes")                          # hashed again beside the GPU work


# ---------------------------------------------------------------------------------------------------------------------
# Frame order and panels
# ---------------------------------------------------------------------------------------------------------------------


def make_schedule(s: HRStudy, part: Part) -> SiblingSchedule:
    """The frozen triplets of the training part as the stream of all three fits.

    .. code-block:: python

        make_schedule(s, part).slots        # 16032
    """
    kept = pd.read_parquet(s.layout.manifest / "triplets.parquet")
    return SiblingSchedule(kept, part.frames, s.cfg["data"]["sibling_text"], s.cfg["experiment_id"])


def comparison_frames(s: HRStudy, schedule: SiblingSchedule) -> list[int]:
    """Training frames on which BF16 is compared with FP32: those of the first update of the third pass.

    .. code-block:: python

        len(comparison_frames(s, schedule))        # 16
    """
    seed = int(s.cfg["training"]["seeds"][0])
    return [int(i) for i in schedule.positions(seed, 2)[:int(s.v2["train"]["effective_batch"])]]


def stream_record(schedule: SiblingSchedule, frames: pd.DataFrame, batch: int, seed: int, passes: int
                  ) -> dict[str, Any]:
    """The digest of every pass and what a system has seen after it: frames shown, distinct frames and views.

    Raises
    ------
    Blocked
        If a pass is no sequence of full batches, is not balanced over views and angles, or repeats a frame.

    .. code-block:: python

        stream_record(schedule, frames, 16, 0, 22)["seen"]["18"]["repeats"]
    """
    if schedule.slots % batch:
        raise Blocked("a pass does not consist of full batches")
    kind, angle, child = (frames[c].to_numpy() for c in ("kind", "alpha_mrad", "child_uuid"))
    streams, seen, used = {}, {}, np.zeros(len(frames), np.int64)
    for j in range(passes):
        p = schedule.shown(j)
        per = pd.crosstab(angle[p.reshape(-1)], kind[p.reshape(-1)]).reindex(columns=list(KINDS), fill_value=0)
        if len(np.unique(p)) != p.size or np.ptp(per.to_numpy()) > 1 or (child[p] != child[p[:, :1]]).any():
            raise Blocked(f"pass {j} repeats a frame, mixes views in a triplet or is not balanced: {per.to_dict()}")
        np.add.at(used, p.reshape(-1), 1)
        streams[str(j)] = schedule.digest(seed, j)
        seen[str(j + 1)] = {"frames_shown": int(used.sum()), "distinct_frames": int((used > 0).sum()),
                            "distinct_views": len(set(child[used > 0])), "repeats": int(used.sum() - (used > 0).sum()),
                            "updates": (j + 1) * schedule.slots // batch}
    names = schedule.triplets[["parent_uuid", "depth_index"]].itertuples(index=False)
    return {"triplets": len(schedule.triplets), "slots": schedule.slots, "updates_per_pass": schedule.slots // batch,
            "streams": streams, "seen": seen,
            "schedule_sha256": stable_key(*(f"{p}:{d}" for p, d in names), *sorted(streams.values()))}


def film_triplets(frames: pd.DataFrame, text: str, count: int) -> np.ndarray:
    """Frames of ``count`` complete triplets per view: one child and depth at all three angles, by a stable key.

    The triplets come from different families as long as there are enough. No result takes part in the choice.

    .. code-block:: python

        film_triplets(primary, "hr-small-film-v1", 16).shape        # (96,)
    """
    chosen = []
    for kind in KINDS:
        own = frames[frames["kind"] == kind]
        groups = {k: g for k, g in own.groupby(["child_uuid", "depth_index"]) if
                  sorted(g["alpha_mrad"]) == sorted(ANGLES)}
        order = sorted(groups, key=lambda k: stable_key(text, kind, *k))
        turn = pd.Series([groups[k]["family_id"].iloc[0] for k in order]).groupby(
            [groups[k]["family_id"].iloc[0] for k in order]).cumcount().to_numpy()
        for i in np.argsort(turn, kind="stable")[:count]:
            chosen.append(groups[order[i]].sort_values("alpha_mrad")["frame"].to_numpy(np.int64))
    return np.concatenate(chosen)


def freeze_schedule(s: HRStudy) -> dict[str, Any]:
    """Retained triplets, the digest of every possible pass and the fixed panels of validation frames.

    .. code-block:: python

        freeze_schedule(s)["seen"]["22"]["updates"]        # 22044
    """
    done = receipt(s, "schedule", hashes=True)
    if done is not None:
        return done["record"]
    out, seed = s.layout.manifest, int(s.cfg["training"]["seeds"][0])
    frames = {p: pd.read_parquet(out / f"{p}.parquet") for p in ("train", "primary")}
    train, primary = frames["train"], frames["primary"]
    labels = receipt(s, "labels")["record"]["parts"]
    check_expected({f"{p}_{k}": labels[p][k] for p, k in (("train", "views"), ("train", "frames"), (
        "primary", "views"), ("primary", "frames"), ("primary", "peaks"), ("primary", "unresolved"))}
        | {f"{p}_order": labels[p]["frame_order_sha256"] for p in ("train", "primary")}, s.cfg["data"]["protocol"])
    kept, dropped = make_triplets(train["parent_uuid"].drop_duplicates().tolist(), int(s.v2["data"]["n_depths"]),
                                  int(s.r7["training"]["triplet_multiple"]), s.r7["panels"])
    schedule = SiblingSchedule(kept, train, s.cfg["data"]["sibling_text"], s.cfg["experiment_id"])
    record = stream_record(schedule, train, int(s.v2["train"]["effective_batch"]), seed,
                           max(s.cfg["training"]["passes"]))
    check_expected({"triplets": len(kept), "dropped": len(dropped), "updates_per_pass": record["updates_per_pass"]},
                   s.cfg["data"]["expected"])
    record |= {"dropped": dropped.to_dict("records"), "stream_key": s.cfg["experiment_id"],
               "comparison_frames": comparison_frames(s, schedule)}
    outputs = [write_table(out / "triplets.parquet", kept[["parent_uuid", "depth_index"]]),
               write_table(out / "dropped_triplets.parquet", dropped)]
    bands, panels = s.r5["evaluation"]["thickness_bands_A"], s.cfg["panels"]
    rows = {k: spread(primary, panels[k]["text"], int(panels[k]["frames"]), bands) for k in ("progress", "examples")}
    rows["film"] = film_triplets(primary, panels["film"]["text"], int(panels["film"]["triplets"]))
    # The most crowded validation frame by its number of reference sites completes the examples.
    rows["examples"] = np.unique(np.append(rows["examples"], int(primary.sort_values(
        ["peaks", "frame"], ascending=[False, True])["frame"].iloc[0])))
    for name, positions in rows.items():
        table = primary.iloc[positions][["frame", "frame_id", "kind", "alpha_mrad", "thickness_A", "family_id",
                                         "child_uuid", "depth_index", "peaks"]]
        outputs.append(write_table(out / f"{name}.parquet", table))
        record[f"{name}_panel"] = {"frames": len(table), "families": int(table["family_id"].nunique()),
                                   "sha256": json_sha256(table["frame_id"].tolist())}
    write_json(out / "schedule.json", record)
    write_receipt(s, "schedule", "hr-prepare", [*outputs, out / "schedule.json"], record, after=["labels"])
    return record


def mixed_order(frames: pd.DataFrame, keys: Sequence[str]) -> np.ndarray:
    """Rows of a balanced panel in turns over the six cells, so that neighbors differ in view and in angle.

    ``keys`` orders the frames within a cell.

    .. code-block:: python

        mixed_order(panel, keys)[:6]        # Z 1, F 2, Z 4, F 1, Z 2, F 4 mrad
    """
    turns = [(KINDS[i % 2], ANGLES[i % 3]) for i in range(6)]
    kind, angle, key = frames["kind"].to_numpy(), frames["alpha_mrad"].to_numpy(), np.asarray(keys)
    columns = []
    for k, a in turns:
        rows = np.flatnonzero((kind == k) & (angle == a))
        columns.append(rows[np.argsort(key[rows], kind="stable")])
    if len({len(c) for c in columns}) != 1:
        raise ValueError("the panel does not hold equally many frames of every view and angle")
    return np.stack(columns, axis=1).reshape(-1)


def freeze_normalization(s: HRStudy) -> dict[str, Any]:
    """The ordered training frames on which every fit gets its final statistics of batch normalization.

    Equally many frames come from every view and angle, spread over families and thickness bands, with views and angles
    in turns. The same frames show how much of each target grid lies above ``covered``.

    Raises
    ------
    Blocked
        If the training part cannot fill a cell or a frame occurs twice.

    .. code-block:: python

        freeze_normalization(s)["frames"]        # 480
    """
    done = receipt(s, "normalization", hashes=True)
    if done is not None:
        return done["record"]
    own, part = s.cfg["panels"]["normalization"], load_part(s, "train", tables=False)
    chosen = part.frames.iloc[spread(part.frames, own["text"], int(own["frames"]), s.r5["evaluation"][
        "thickness_bands_A"])]
    sizes = chosen.groupby(["kind", "alpha_mrad"]).size()
    if chosen["frame_id"].duplicated().any() or len(sizes) != len(KINDS) * len(ANGLES) or set(sizes) != {
            int(own["frames"])} or not (chosen["role"] == "detector").all():
        raise Blocked(f"the normalization panel is not balanced: {sizes.to_dict()}")
    # Within a cell the order follows a key, so that neighbors in the list are unrelated.
    panel = chosen.iloc[mixed_order(chosen, [stable_key(own["text"], f) for f in chosen["frame_id"]])]
    table = panel[["frame", "frame_id", "kind", "alpha_mrad", "thickness_A", "family_id", "parent_uuid", "child_uuid",
                   "depth_index"]].assign(part="train", position=np.arange(len(panel)))
    coverage = target_coverage(s, part, panel, float(own["covered"]))
    out = s.layout.manifest
    outputs = [write_table(out / f"{k}.parquet", v) for k, v in (
        ("normalization", table), ("target_coverage", coverage))]
    total = coverage.groupby("level")[["valid", "covered"]].sum()
    record = {"frames": len(table), "per_cell": int(own["frames"]), "families": int(table["family_id"].nunique()),
              "sha256": json_sha256(table["frame_id"].tolist()), "covered_above": float(own["covered"]),
              "target_coverage": {str(k): float(v) for k, v in (total["covered"] / total["valid"]).items()}}
    write_receipt(s, "normalization", "hr-prepare", outputs, record, after=["labels", "inputs", "schedule"])
    return record


def target_coverage(s: HRStudy, part: Part, panel: pd.DataFrame, above: float) -> pd.DataFrame:
    """Valid pixels of every target grid, and those with a target above ``above``, by view and angle.

    .. code-block:: python

        target_coverage(s, part, panel, 0.99).groupby("level")[["valid", "covered"]].sum()
    """
    examples = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), panel["frame"].to_numpy(np.int64))
    rows = []
    for k, (kind, angle) in enumerate(zip(panel["kind"], panel["alpha_mrad"], strict=True)):
        item = examples[k]
        for level in range(LEVELS):
            y, valid = item[f"heatmap_lv{level}"], item[f"valid_lv{level}"] > 0
            rows.append({"level": level, "side": int(y.shape[-1]), "kind": kind, "alpha_mrad": angle,
                         "valid": int(valid.sum()), "covered": int(((y > above) & valid).sum())})
    return pd.DataFrame(rows).groupby(["level", "side", "kind", "alpha_mrad"], as_index=False).sum()


def prepare_planes(s: HRStudy, threads: int) -> dict[str, Any]:
    """The original measured planes of the validation frames, for the recount of all brightness values and for figures.

    .. code-block:: python

        prepare_planes(s, 32)["frames"]        # 5550
    """
    done = receipt(s, "planes")
    if done is not None:
        return done["record"]
    frames, path = pd.read_parquet(s.layout.manifest / "primary.parquet"), s.layout.fcunet / "meas.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, read_planes(s, frames, ("dataMeas",), threads, "scoring")["dataMeas"])
    write_receipt(s, "planes", "hr-prepare", [path], {"frames": len(frames)}, after=["labels"])
    return {"frames": len(frames)}


# ---------------------------------------------------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------------------------------------------------


def protocol_identity(s: HRStudy) -> dict[str, Any]:
    """Everything that may not change after the first fit: science, data digests, frame orders, operators and code.

    .. code-block:: python

        json_sha256(protocol_identity(s))
    """
    records = {k: receipt(s, k) for k in STEPS}
    missing = [k for k, v in records.items() if v is None]
    if missing:
        raise Blocked(f"unfinished preparation: {', '.join(missing)}")
    return {"science_sha256": science_sha256(s), "code": {k: code_digest(k) for k in FROZEN_CODE},
            "data": {k: json_sha256({n: m["sha256"] for n, m in v["outputs"].items()}) for k, v in records.items()},
            "layout_sha256": sha256_file(architecture_file(s)), "operators": json_sha256(O.recipe(s)),
            "schedule_sha256": records["schedule"]["record"]["schedule_sha256"]}


def source_files() -> list[Path]:
    """Every source, configuration and job file that can influence the study.

    .. code-block:: python

        len(source_files())
    """
    patterns = ("src/bragg_spotiflow/**/*.py", "src/bragg_spotiflow/hr_small/csrc/**/*", "configs/*.yaml",
                "slurm/*hr_small*", "pyproject.toml")
    return sorted(p for pattern in patterns for p in PROJECT_ROOT.glob(pattern) if p.is_file())


def random_streams(s: HRStudy) -> list[dict[str, str]]:
    """Every named random stream of the study. Streams of different names are independent.

    .. code-block:: python

        [r["use"] for r in random_streams(s)]
    """
    own = s.cfg["experiment_id"]
    rows = (("U-Net, heatmap heads and flow head (heads equal in all systems)", s.v2["experiment_id"], "init:random"),
            ("angle encoder and FiLM projections (equal in all systems)", s.r4["experiment_id"], "module:angle_mlp"),
            ("backbone of HRFormer-Small", own, "backbone:hrformer_s"),
            ("backbone of HRVMamba-Small", own, "backbone:hrvmamba_s"),
            ("order of the frames, equal for all systems", own, "slot-order:<pass>"),
            ("dropout and drop path", own, "stochastic:<system>:<update>"),
            ("numerical checks and timing", own, "checks:<name>"))
    return [{"use": use, "experiment_id": name, "stream": stream} for use, name, stream in rows]


def initial_models(s: HRStudy) -> dict[str, Any]:
    """Starting state and components of every system; the matched parts must be equal.

    Raises
    ------
    Blocked
        If heads, flow head, angle encoder or FiLM projections differ between the systems.

    .. code-block:: python

        initial_models(s)["hrformer_s"]["state_sha256"]
    """
    out: dict[str, Any] = {}
    for system in SYSTEMS:
        model = build_model(s, system)
        out[system] = identity(model) | {"components": parameter_rows(model), "removed": model.removed}
    if len({json_sha256(v["matched"]) for v in out.values()}) != 1:
        raise Blocked("the systems do not start with the same heads, flow head and angle input")
    return out


def freeze_protocol(s: HRStudy) -> dict[str, Any]:
    """Write ``protocol.json`` and a snapshot of the sources once.

    Raises
    ------
    Blocked
        If the study was frozen for other data or code and a result of the GPU exists.

    .. code-block:: python

        freeze_protocol(s)["identity_sha256"]
    """
    now, path = protocol_identity(s), s.layout.root / "protocol.json"
    if path.is_file():
        old = read_json(path)
        changed = [k for k in now if old["identity"].get(k) != now[k]]
        if not changed and receipt(s, "protocol") is not None:
            return old
        if changed and any(s.layout.fits.glob("*/*/fit.json")):
            raise Blocked(f"the protocol was frozen for another {changed} and fits exist; use a new experiment_id")
    snapshot, files = s.layout.root / "source.zip", source_files()
    with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(PROJECT_ROOT))
    records = {k: receipt(s, k)["record"] for k in STEPS}
    record = {
        "identity": now, "identity_sha256": json_sha256(now), "created_utc": utc(),
        "experiment_id": s.cfg["experiment_id"], "revision": code_revision(PROJECT_ROOT),
        "sources": {str(f.relative_to(PROJECT_ROOT)): sha256_file(f) for f in files},
        "study": {k: v for k, v in s.cfg.items() if k not in ("resources", "package")},
        "science": {"a8_rule": s.rule, "inputs": s.v2["inputs"], "loss": s.v2["loss"], "optimizer": {
            k: s.v2["train"][k] for k in ("lr", "min_lr", "weight_decay", "betas", "effective_batch", "deterministic")}
            | {"warmup": s.cfg["training"]["warmup"]},
            "measurement": s.r5["measurement"], "evaluation": s.r5["evaluation"]},
        "cohort": {k: records["census"][k] for k in ("usable", "exclusion", "rejected_unrotated_folders")}
        | {"parts": records["labels"]["parts"]}, "environment": environment_report(s.v2),
        "operators": O.recipe(s), "random_streams": random_streams(s), "initial": initial_models(s),
        "statements": [ONE_SEED, SEEN, "The confidence is a ranking score, not a calibrated probability."]}
    write_json(path, record)
    write_receipt(s, "protocol", "hr-prepare", [path, snapshot], {"identity_sha256": record["identity_sha256"]},
                  after=list(STEPS))
    return record


def verify_protocol(s: HRStudy) -> dict[str, Any]:
    """The frozen protocol, after comparing it with the present configuration, data records and code.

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
        raise Blocked(f"the study differs from its protocol in {changed or 'its own digest'}")
    small = [k for k in STEPS if k not in LARGE and receipt(s, k, hashes=True) is None]
    if small:
        raise Blocked(f"outputs of {', '.join(small)} changed on disk")
    return record


def altered(s: HRStudy) -> list[str]:
    """Steps whose large arrays no longer have their recorded hashes; reading them also warms the file cache.

    .. code-block:: python

        altered(s)        # []
    """
    return [k for k in LARGE if receipt(s, k, hashes=True) is None]


def run_prepare(s: HRStudy, workers: int) -> dict[str, Any]:
    """Run all unfinished steps in order; their times go to ``accounting/prepare.jsonl``.

    .. code-block:: python

        run_prepare(load_study(), workers=128)["seconds"]
    """
    actions: Mapping[str, Any] = {
        "operators": lambda: O.build(s), "census": lambda: run_census(s, min(workers, 32)),
        "integrity": lambda: run_integrity(s, workers), "labels": lambda: prepare_labels(s, workers),
        "inputs": lambda: prepare_inputs(s, min(workers, 64)), "calibration": lambda: calibrate(s, workers),
        "references": lambda: measure_references(s, workers), "schedule": lambda: freeze_schedule(s),
        "normalization": lambda: freeze_normalization(s), "candidates": lambda: keep_candidates(s, workers),
        "planes": lambda: prepare_planes(s, min(workers, 32)), "protocol": lambda: freeze_protocol(s)}
    seconds = {}
    for name, action in actions.items():
        start = time.time()
        action()
        seconds[name] = round(time.time() - start, 1)
        print(f"[{utc()}] {name}: {seconds[name]:.1f} s", flush=True)
        log_step(s, "prepare", name, seconds[name])
    return {"seconds": seconds, "protocol": verify_protocol(s)["identity_sha256"]}


__all__ = ["FROZEN_CODE", "LARGE", "STEPS", "altered", "comparison_frames", "film_triplets", "freeze_normalization",
           "freeze_protocol", "freeze_schedule", "initial_models", "make_schedule", "mixed_order", "prepare_planes",
           "protocol_identity", "random_streams", "run_prepare", "source_files", "stream_record", "target_coverage",
           "verify_protocol"]
