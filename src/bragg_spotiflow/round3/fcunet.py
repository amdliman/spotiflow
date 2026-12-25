"""Stages of the frozen FCU-Net benchmark: provenance, CPU reference, acceptance, inference and timing.

Everything lives in ``<run>/fcunet``. The network is never trained, fine-tuned or recalibrated. Each stage keeps its
finished, verified output, so the comparator can be repaired and resumed without touching the Spotiflow fits.

- :func:`prepare` (CPU): verify the pinned archive, copy the weights, run the released TensorFlow model on the fixed
  validation panel, and record the overlap of our splits with the parent simulation library.
- :func:`accept` (GPU): all checks of :mod:`bragg_spotiflow.round3.fcunet_checks`; decides the route.
- :func:`infer` (GPU) or :func:`cpu_maps` (CPU route): five-pass averages and all maxima of a split.

.. code-block:: python

    prepare(s, workers=64)
    accept(s, "cuda", pool)["route"]        # 'gpu', 'cpu' or 'blocked'
    infer(s, "validation", "cuda", pool)
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.data import read_catalog, reduced_composition
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.fcunet_checks import acceptance
from bragg_spotiflow.round3.fcunet_port import FCUNet, average_passes, pass_seed, plain_maps
from bragg_spotiflow.round3.figures import input_check
from bragg_spotiflow.round3.frames import (
    WRONG_ALPHA,
    Labels,
    cell_panel,
    load_labels,
    load_manifest,
    probes_by_angle,
    read_raw,
    split_frames,
    take_frames,
)
from bragg_spotiflow.round3.plan import maxima_record
from bragg_spotiflow.round3.predict import fcunet_table, maxima_of_maps
from bragg_spotiflow.round3.settings import Settings, package_digest, require_open, utc

MODULES = ("round3/fcunet.py", "round3/fcunet_port.py", "round3/fcunet_checks.py", "round3/fcunet_tf.py",
           "round3/maxima.py", "round3/predict.py")
PARENT_LIBRARY = "1625776961_master_rotation_dataframe.pkl"
TF_THREADS = 8


class Blocked(RuntimeError):
    """The comparator cannot be used yet; the message says why. Spotiflow stages are not affected."""


def run_tf(s: Settings, action: str, out: Path, inputs: Path | None = None, repeats: int = 4) -> None:
    """One call of the TensorFlow script in its own environment; the log is kept next to the output.

    .. code-block:: python

        run_tf(s, "weights", s.layout.fcunet / "weights.npz")
    """
    f = s.r3["fcunet"]
    command = [f["python"], "-I", str(Path(__file__).with_name("fcunet_tf.py")), action, "--project", f["project"],
               "--release", f["release"], "--out", str(out), "--passes", str(f["passes"]), "--repeats", str(repeats),
               "--threads", str(TF_THREADS), *(["--inputs", str(inputs)] if inputs else [])]
    env = os.environ | {"OMP_NUM_THREADS": str(TF_THREADS), "KERAS_HOME": str(s.layout.fcunet / "keras"),
                        "CUDA_VISIBLE_DEVICES": ""}
    with open(out.with_suffix(".log"), "w") as log:
        code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        tail = out.with_suffix(".log").read_text().splitlines()[-3:]
        raise Blocked(f"TensorFlow {action} failed ({code}): {' | '.join(tail)}")


# ---------------------------------------------------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------------------------------------------------


def verify_archive(s: Settings) -> dict[str, Any]:
    """Size and SHA-256 of the pinned local archive against the registered values.

    .. code-block:: python

        verify_archive(s)["sha256"]
    """
    f = s.r3["fcunet"]
    path = Path(f["zip"])
    if not path.is_file():
        raise Blocked(f"the pinned archive is missing: {path}")
    got = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if got != {"bytes": f["zip_bytes"], "sha256": f["zip_sha256"]}:
        raise Blocked(f"the local archive differs from the pinned checkpoint: {got}")
    return got | {"file": path.name, "source": "py4DSTEM registry, Google Drive file 1qzh69ZWRedpihTyLVsMWZl8RqqRZIubO",
                  "note": "the registry calls it the latest weights; that it is the paper's exact checkpoint is not "
                          "documented"}


def parent_overlap(s: Settings) -> dict[str, Any]:
    """How much of each split occurs in the parent simulation library, by material, composition, structure and family.

    The library is the likely source of the released model's training patterns. Membership is measured here; which
    patterns the released weights saw is not published, so exposure stays unknown.

    .. code-block:: python

        parent_overlap(s)["splits"]["test"]["materials_in_library"]
    """
    parent = pd.read_pickle(Path(s.v2["paths"]["data_root"]) / PARENT_LIBRARY)
    kind = parent["rotation_type"].astype(str)
    materials = {k: set(parent.loc[kind == k, "mat_id"].astype(str)) for k in sorted(kind.unique())}
    everything = set().union(*materials.values())
    compositions = {reduced_composition(z) for z in parent["atomic_numbers"]}
    structures = set(parent["uuid"].astype(str))
    catalog = read_catalog(s.v2).drop_duplicates("uuid").set_index("uuid")["composition"]
    manifest = load_manifest(s)
    splits = {}
    for split in ("train", "validation", "test"):
        m = manifest[manifest["split"] == split].drop_duplicates("uuid")
        inside = m["mat_id"].isin(everything)
        rotated = m["mat_id"].isin(set().union(*(v for k, v in materials.items() if k != "unrotated")))
        splits[split] = {
            "materials": int(m["mat_id"].nunique()), "materials_in_library": int(m.loc[inside, "mat_id"].nunique()),
            **{f"materials_in_library_{k}": int(m.loc[m["mat_id"].isin(v), "mat_id"].nunique())
               for k, v in materials.items()},
            "compositions_in_library": int(catalog.loc[m["uuid"]].isin(compositions).sum()),
            "structures": len(m), "structures_in_library": int(m["uuid"].isin(structures).sum()),
            "families": int(m["family_id"].nunique()),
            "families_in_library": int(m.loc[inside, "family_id"].nunique()),
            "families_in_library_other_orientation": int(m.loc[rotated, "family_id"].nunique())}
    return {"library": PARENT_LIBRARY, "library_rows": len(parent),
            "library_orientations": kind.value_counts().to_dict(),
            "splits": splits, "membership": "measured by identifier",
            "exposure": "unknown: the list of training patterns of the released weights is not published",
            "reading": "a better FCU-Net score could reflect familiar materials; no result here establishes "
                       "performance on unseen materials for FCU-Net"}


# ---------------------------------------------------------------------------------------------------------------------
# Panel and CPU reference
# ---------------------------------------------------------------------------------------------------------------------


def panel_labels(s: Settings) -> Labels:
    """The fixed validation panel of the acceptance checks.

    .. code-block:: python

        panel_labels(s).frames.groupby("alpha_mrad").size()    # 12 each
    """
    p, labels = s.r3["fcunet"]["panel"], load_labels(s, "validation")
    return take_frames(labels, cell_panel(labels, p["thicknesses_A"], int(p["per_cell"]), p["seed_text"]))


def _shards(n: int, workers: int) -> list[slice]:
    k = max(1, min(n, workers // TF_THREADS))
    return [slice(i, None, k) for i in range(k)]


def prepare(s: Settings, workers: int) -> dict[str, Any]:
    """Archive, weights, provenance, panel arrays and the reference passes of the released model on the CPU.

    .. code-block:: python

        prepare(s, workers=96)
    """
    root, record_path = s.layout.fcunet, s.layout.fcunet / "reference.json"
    identity = {"fcunet_sha256": json_sha256({k: v for k, v in s.r3["fcunet"].items() if k not in ("python", "batch")}),
                "tf_code_sha256": package_digest("round3/fcunet_tf.py")}
    if record_path.is_file() and (old := read_json(record_path))["identity"] == identity and all(
            sha256_file(root / n) == v for n, v in old["sha256"].items()):
        return old
    root.mkdir(parents=True, exist_ok=True)
    archive = verify_archive(s)
    write_json(root / "provenance.json", parent_overlap(s))
    run_tf(s, "weights", root / "weights.npz")
    labels = panel_labels(s)
    raw, probes = read_raw(s, labels.frames, ("dataMeas", "dataPots")), probes_by_angle(s, load_manifest(s))
    ids = labels.frames["frame_id"].to_numpy(str)
    panel = {"frame_id": ids, "meas": raw["dataMeas"], "probe": raw["dataProbe"], "pots": raw["dataPots"],
             "wrong_probe": np.stack([probes[WRONG_ALPHA[int(a)]] for a in labels.frames["alpha_mrad"]])}
    np.savez(root / "panel.npz", **panel)
    shards = _shards(len(ids), workers)
    for k, part in enumerate(shards):
        np.savez(root / f"panel_{k}.npz", **{n: v[part] for n, v in panel.items() if n != "pots"})
    repeats = int(s.r3["fcunet"]["accept"]["repeats"])
    with ThreadPoolExecutor(len(shards)) as pool:
        list(pool.map(lambda k: run_tf(s, "reference", root / f"reference_{k}.npz", root / f"panel_{k}.npz", repeats),
                      range(len(shards))))
    merged: dict[str, np.ndarray] = {}
    records = []
    for k, part in enumerate(shards):
        with np.load(root / f"reference_{k}.npz") as z:
            for n in ("mean", "std", "wrong_mean", "plain", "wrong_plain"):
                merged.setdefault(n, np.empty((len(ids), *z[n].shape[1:]), np.float32))[part] = z[n]
        records.append(read_json(root / f"reference_{k}.json"))
        for name in (f"panel_{k}.npz", f"reference_{k}.npz", f"reference_{k}.json"):
            (root / name).unlink()
    np.savez(root / "reference.npz", frame_id=ids, **merged)
    record = {"utc": utc(), "identity": identity, "archive": archive, "records": records,
              "versions": records[0]["versions"], "sha256": {n: sha256_file(root / n) for n in (
                  "weights.npz", "panel.npz", "reference.npz")},
              "cpu_seconds_per_pass": float(np.median([r["seconds_per_pass_median"] for r in records])),
              "cpu_threads_per_process": TF_THREADS, "cpu_batch": 1}
    write_json(record_path, record)
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Acceptance and inference
# ---------------------------------------------------------------------------------------------------------------------


def port_on_panel(s: Settings, net: FCUNet, panel: Mapping[str, np.ndarray], device: str) -> dict[str, np.ndarray]:
    """Dropout-free maps and independent seeded five-pass averages of the port on the panel.

    .. code-block:: python

        port_on_panel(s, net, panel, "cuda")["mean"].shape    # (36, 4, 256, 256)
    """
    f, ids = s.r3["fcunet"], panel["frame_id"].tolist()
    out = {"plain": plain_maps(net, panel["meas"], panel["probe"], device),
           "wrong_plain": plain_maps(net, panel["meas"], panel["wrong_probe"], device)}
    repeats, step = int(f["accept"]["repeats"]), 6
    out |= {n: np.empty((len(ids), repeats, 256, 256), np.float32) for n in ("mean", "std")}
    for a in range(0, len(ids), step):
        x, p = (torch.from_numpy(panel[n][a:a + step]).to(device) for n in ("meas", "probe"))
        for r in range(repeats):
            # Repeat 0 has the seeds of the benchmark run itself.
            m, d = average_passes(net, x, p, ids[a:a + step], int(f["passes"]), r)
            out["mean"][a:a + step, r], out["std"][a:a + step, r] = m.cpu().numpy(), d.cpu().numpy()
    return out


def accept(s: Settings, device: str, pool: Executor | None) -> dict[str, Any]:
    """Run every technical check and record the route: ``gpu``, ``cpu`` (port failed) or ``blocked`` (contract failed).

    .. code-block:: python

        accept(s, "cuda", pool)["route"]
    """
    root, path = s.layout.fcunet, s.layout.fcunet / "acceptance.json"
    reference = read_json(root / "reference.json")
    identity = reference["identity"] | {"code_sha256": package_digest(*MODULES), "reference_sha256":
                                        reference["sha256"]["reference.npz"]}
    if path.is_file() and (old := read_json(path))["identity"] == identity:
        return old
    with np.load(root / "panel.npz") as z:
        panel = {k: z[k] for k in z.files}
    with np.load(root / "reference.npz") as z:
        ref = {k: z[k] for k in z.files}
    net = FCUNet.from_weights(root / "weights.npz").to(device)
    before = json_sha256({k: sha for k, sha in _state(net).items()})
    port = port_on_panel(s, net, panel, device)
    labels = panel_labels(s)
    record, table = acceptance(s, panel, ref, port, labels, reference["records"], pool)
    unchanged = json_sha256(_state(net)) == before
    record["checks"]["port_weights_unchanged"] = {"value": unchanged, "limit": True, "passed": unchanged}
    route = "blocked" if not record["contract_passed"] else "gpu" if record["gpu_passed"] and unchanged else "cpu"
    record |= {"route": route, "utc": utc(), "identity": identity, "device": torch.cuda.get_device_name(0)
               if device.startswith("cuda") else device, "amendments": s.r3["fcunet"]["amendments"],
               "failed": [k for k, v in record["checks"].items() if not v["passed"]]}
    table.to_csv(root / "contract_panel.csv", index=False)
    input_check(panel, ref, labels.frames, labels.references, root / "input_check.png")
    np.savez_compressed(root / "panel_port.npz", mean=port["mean"][:, 0], std=port["std"][:, 0])
    write_json(path, record)
    return record


def _state(net: torch.nn.Module) -> dict[str, str]:
    import hashlib

    return {k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k, v in net.state_dict().items()}


def route(s: Settings) -> str:
    """The recorded route; raises if the comparator is not ready.

    .. code-block:: python

        route(s)   # 'gpu'
    """
    path = s.layout.fcunet / "acceptance.json"
    if not path.is_file():
        raise Blocked("FCU-Net has not passed its acceptance stage yet")
    record = read_json(path)
    if record["route"] == "blocked":
        raise Blocked(f"the FCU-Net input contract is unverified; failed checks: {record['failed']}")
    return record["route"]


def _identity(s: Settings, frames: pd.DataFrame) -> dict[str, Any]:
    return {"acceptance_sha256": sha256_file(s.layout.fcunet / "acceptance.json"), "route": route(s),
            "frame_order_sha256": json_sha256(frames["frame_id"].tolist())}


def finished(s: Settings, split: str, frames: pd.DataFrame) -> dict[str, Any] | None:
    """Record of a verified maxima table that belongs to the current acceptance, else ``None``.

    .. code-block:: python

        finished(s, "validation", frames)
    """
    path = s.layout.maxima / f"FCUNet_{split}.json"
    if not path.is_file():
        return None
    record = read_json(path)
    same = all(record.get(k) == v for k, v in _identity(s, frames).items())
    return record if same and sha256_file(path.with_suffix(".parquet")) == record["sha256"] else None


def _finish(s: Settings, split: str, frames: pd.DataFrame, table: pd.DataFrame, spread: pd.DataFrame,
            **extra: Any) -> dict[str, Any]:
    atomic_parquet(spread, s.layout.fcunet / f"{split}_spread.parquet")
    f = s.r3["fcunet"]
    return maxima_record(s.layout.maxima / f"FCUNet_{split}.parquet", table, system="FCUNet", split=split,
                         frames=len(frames), passes=int(f["passes"]),
                         median_pass_std_over_rms=float((spread["pass_std_rms"] / spread["map_rms"]).median()),
                         **_identity(s, frames), **extra)


def infer(s: Settings, split: str, device: str, pool: Executor | None) -> dict[str, Any]:
    """Five-pass averages, their maps and all maxima of one split on the GPU route.

    .. code-block:: python

        infer(s, "validation", "cuda", pool)["seconds"]
    """
    require_open(s, split)
    frames = split_frames(load_manifest(s), split)
    if route(s) != "gpu":
        raise Blocked("the GPU port failed its checks; the CPU route applies")
    if (old := finished(s, split, frames)) is not None:
        return old
    net = FCUNet.from_weights(s.layout.fcunet / "weights.npz").to(device)
    table, spread, seconds = fcunet_table(s, net, frames, device, pool, s.layout.fcunet / f"{split}_maps.npy")
    first = frames["frame_id"].iloc[0]
    return _finish(s, split, frames, table, spread, seconds=seconds, device=torch.cuda.get_device_name(0)
                   if device.startswith("cuda") else device, seeds={
                       "rule": "SHA-256 of 'round3-fcunet:<frame_id>:<repeat>:<pass>' (first 8 bytes, little endian) "
                               "mod 2^31 - 1, repeat 0", "example": {"frame_id": first, "seeds": [
                                   pass_seed(first, 0, k) for k in range(int(s.r3["fcunet"]["passes"]))]}})


def cpu_maps(s: Settings, split: str, workers: int, pool: Executor | None) -> dict[str, Any]:
    """The CPU route: the released TensorFlow model itself, in parallel processes, then the same peak extraction.

    The saved dropout operations cannot be seeded, so these passes are independent but not repeatable; the averaged
    maps are stored and scored once.

    .. code-block:: python

        cpu_maps(s, "validation", 128, pool)
    """
    require_open(s, split)
    frames, root = split_frames(load_manifest(s), split), s.layout.fcunet
    if (old := finished(s, split, frames)) is not None:
        return old
    shards, start = _shards(len(frames), workers), time.time()

    def work(k: int) -> None:
        source, out = root / f"{split}_in_{k}.npz", root / f"{split}_out_{k}.npz"
        if not out.with_suffix(".json").is_file():
            part = frames.iloc[shards[k]].reset_index(drop=True)
            raw = read_raw(s, part, ("dataMeas",), 2)
            np.savez(source, frame_id=part["frame_id"].to_numpy(str), meas=raw["dataMeas"], probe=raw["dataProbe"])
            run_tf(s, "average", out, source)
            source.unlink()

    with ThreadPoolExecutor(len(shards)) as threads:
        list(threads.map(work, range(len(shards))))
    maps = np.empty((len(frames), 256, 256), np.float32)
    spread = np.empty((len(frames), 3))
    for k, part in enumerate(shards):
        with np.load(root / f"{split}_out_{k}.npz") as z:
            maps[part] = z["mean"]
            rms = [np.sqrt((z[n].astype(np.float64) ** 2).mean(axis=(1, 2))) for n in ("mean", "std")]
            spread[part] = np.column_stack([*rms, z["mean"].max(axis=(1, 2))])
    np.save(root / f"{split}_maps.npy", maps)
    table = maxima_of_maps(s, maps, frames["alpha_mrad"].to_numpy(), pool)
    per_frame = pd.DataFrame(spread, columns=["map_rms", "pass_std_rms", "map_max"]).assign(
        frame_id=frames["frame_id"].to_numpy())
    record = _finish(s, split, frames, table, per_frame, seconds={"total": time.time() - start}, device="cpu",
                     seeds={"rule": "the saved dropout operations hold no seed; passes are not repeatable"})
    for k in range(len(shards)):
        for suffix in (".npz", ".json", ".log"):
            (root / f"{split}_out_{k}{suffix}").unlink(missing_ok=True)
    return record


def training_examples(s: Settings, device: str, pool: Executor | None) -> dict[str, Any]:
    """Averaged maps and maxima of the named **training** examples (display only; no metric uses them).

    On the CPU route the released TensorFlow model makes the maps. A finished table is kept.

    .. code-block:: python

        training_examples(s, "cuda", pool)["rows"]
    """
    from bragg_spotiflow.round3.examples import named_cases

    frames = split_frames(load_manifest(s), "train")
    frames = frames[frames["frame_id"].isin(named_cases(s, "train")["frame_id"])].reset_index(drop=True)
    if (old := finished(s, "examples", frames)) is not None:
        return old
    root = s.layout.fcunet
    if route(s) == "gpu" and not device.startswith("cuda") and read_json(root / "acceptance.json")["device"] != device:
        raise Blocked("the FCU-Net maps of the training examples belong to the GPU stage")
    if route(s) == "gpu":
        net = FCUNet.from_weights(root / "weights.npz").to(device)
        table, spread, seconds = fcunet_table(s, net, frames, device, pool, root / "examples_maps.npy")
        return _finish(s, "examples", frames, table, spread, seconds=seconds, device=device)
    raw = read_raw(s, frames)
    np.savez(root / "examples_in.npz", frame_id=frames["frame_id"].to_numpy(str), meas=raw["dataMeas"],
             probe=raw["dataProbe"])
    run_tf(s, "average", root / "examples_out.npz", root / "examples_in.npz")
    with np.load(root / "examples_out.npz") as z:
        maps, std = z["mean"], z["std"]
    np.save(root / "examples_maps.npy", maps)
    spread = pd.DataFrame({"map_rms": np.sqrt((maps ** 2).mean(axis=(1, 2))), "pass_std_rms": np.sqrt((std ** 2).mean(
        axis=(1, 2))), "map_max": maps.max(axis=(1, 2)), "frame_id": frames["frame_id"].to_numpy()})
    table = maxima_of_maps(s, maps, frames["alpha_mrad"].to_numpy(), pool)
    return _finish(s, "examples", frames, table, spread, seconds={}, device="cpu")


def ensure(s: Settings, split: str, workers: int, pool: Executor | None) -> dict[str, Any]:
    """Maxima of a split for a CPU stage: the finished GPU result, or the CPU route if that was decided.

    .. code-block:: python

        ensure(s, "validation", 128, pool)
    """
    frames = split_frames(load_manifest(s), split)
    if route(s) == "cpu":
        return cpu_maps(s, split, workers, pool)
    if (old := finished(s, split, frames)) is None:
        raise Blocked(f"FCU-Net {split} inference has not finished")
    return old


# ---------------------------------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------------------------------


def benchmark_timing(s: Settings, models: Mapping[str, tuple[torch.nn.Module, torch.nn.Module]], frames: pd.DataFrame,
                     device: str, batches: Sequence[int] = (1, 32), rounds: int = 5) -> dict[str, Any]:
    """Seconds per frame of both systems on the same device, frames, batch sizes and boundaries.

    From raw planes in memory to the final peak list: preprocessing, network (five passes for FCU-Net), transfer and
    decoding in one process without a worker pool. Reading files and model loading are excluded and stated. The first
    call of each setting is discarded; the median of the others is reported.

    .. code-block:: python

        benchmark_timing(s, {"E4-s0": (model, head)}, frames.iloc[:32], "cuda")["FCUNet"]["32"]
    """
    from bragg_spotiflow.inputs import log_window
    from bragg_spotiflow.round3.predict import _fcunet_chunk, _spotiflow_chunk, decoder, spotiflow_maps

    raw = read_raw(s, frames)
    alphas, ids = frames["alpha_mrad"].to_numpy(), frames["frame_id"].tolist()
    inp, f, cuda = s.v2["inputs"], s.r3["fcunet"], device.startswith("cuda")
    # A port that failed its checks is not a fair clock; the CPU passes are timed in ``reference.json``.
    net = FCUNet.from_weights(s.layout.fcunet / "weights.npz").to(device) if route(s) == "gpu" else None

    def spotiflow(model: Any, head: Any, n: int) -> tuple[float, float]:
        x = log_window(raw["dataMeas"][:n], inp["log_offset"], inp["log_ceiling"])
        maps = spotiflow_maps(model, head, x, device)
        t = time.perf_counter()
        _spotiflow_chunk((alphas[:n], *maps, *decoder(s)))
        return t, time.perf_counter()

    def fcunet(n: int) -> tuple[float, float]:
        mean, _ = average_passes(net, torch.from_numpy(raw["dataMeas"][:n]).to(device),
                                 torch.from_numpy(raw["dataProbe"][:n]).to(device), ids[:n], int(f["passes"]))
        maps = mean.cpu().numpy()
        t = time.perf_counter()
        _fcunet_chunk((alphas[:n], maps, decoder(s)[0], f["contrast"], int(f["upsample_factor"])))
        return t, time.perf_counter()

    systems: dict[str, Any] = {k: (lambda n, m=m: spotiflow(*m, n)) for k, m in models.items()}
    if net is not None:
        systems["FCUNet"] = fcunet
    out: dict[str, Any] = {"device": torch.cuda.get_device_name(0) if cuda else "cpu", "frames": len(frames),
                           "boundary": "raw planes in memory to final peak list, one process; file reading and model "
                                       "loading excluded", "decode_threads": 1}
    for name, run in systems.items():
        out[name] = {}
        for n in batches:
            n = min(n, len(frames))
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            total, decode = [], []
            for r in range(rounds + 1):
                start = time.perf_counter()
                middle, end = run(n)
                if r:
                    total.append((end - start) / n)
                    decode.append((end - middle) / n)
            out[name][str(n)] = {"seconds_per_frame": float(np.median(total)),
                                 "network_seconds_per_frame": float(np.median(np.array(total) - decode)),
                                 "decode_seconds_per_frame": float(np.median(decode)),
                                 "latency_seconds": float(np.median(total)) * n,
                                 "gpu_peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None}
    return out
