"""Colin Ophus's released FCU-Net on the rotated frames: panel, reference, five-pass maps, acceptance and peak lists.

The network is frozen; nothing here trains, tunes or recalibrates it. The acceptance checks and their limits are those
of Round 3, on a new panel of rotated detector-training frames. Their input contract is judged on the CPU before any
GPU time is spent. The GPU only makes maps. Whether its port may be used, and every peak list, is decided on the CPU
afterwards; if the port fails, the released TensorFlow model makes the maps on the CPU.

.. code-block:: python

    prepare(s, 128); prepare_planes(s, 64)        # CPU job before the GPU job
    port_maps(s, "cuda")                          # GPU job
    accept(s, pool)["route"]                      # CPU job after it: 'gpu', 'cpu' or 'blocked'
    detections(s, 128, pool)                      # all maxima with every score
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import a7
from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.data import _plane_digest, disk_radius_px, reduced_composition
from bragg_spotiflow.rotated.arrays import load_part, sites_per_frame
from bragg_spotiflow.rotated.guard import RotatedGuard
from bragg_spotiflow.rotated.settings import KINDS, Study, finished, receipt, write_receipt
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3 import fcunet as F3
from bragg_spotiflow.round3.fcunet_checks import acceptance
from bragg_spotiflow.round3.fcunet_port import FCUNet, average_passes, pass_seed
from bragg_spotiflow.round3.frames import WRONG_ALPHA, Labels, cell_panel
from bragg_spotiflow.round3.predict import maxima_of_maps
from bragg_spotiflow.round4.data import check_probe
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table

BATCH = 32
PROBE_CHECKS = ("correct_probe_fraction", "correct_probe_each_angle")
IDENTITY = "probe_identity"                              # every probe is that of its own file, stack and angle
PORT_CHECKS = ("port_relative_l2", "repeat_distance_ratio", "spread_ratio", "map_mean_z", "map_max_z",
               "peak_ap_difference")


# ---------------------------------------------------------------------------------------------------------------------
# Before the GPU
# ---------------------------------------------------------------------------------------------------------------------


def overlap(s: Study, frames: pd.DataFrame) -> dict[str, Any]:
    """How far the scored views occur in the parent simulation library of the released model.

    The library is the likely source of its training patterns, but no list of them is published. So an exact overlap
    can never be verified here: a view in the library is a *possible* overlap, any other view is *unknown*.

    .. code-block:: python

        overlap(s, primary)["views"]        # {'verified': 0, 'possible': 74, 'unknown': 0}
    """
    library = pd.read_pickle(Path(s.v2["paths"]["data_root"]) / F3.PARENT_LIBRARY)
    ids, materials = set(library["uuid"].astype(str)), set(library["mat_id"].astype(str))
    compositions = {reduced_composition(z) for z in library["atomic_numbers"]}
    known = pd.read_parquet(s.layout.manifest / "views.parquet").set_index("child_uuid")
    views = frames.drop_duplicates("child_uuid").set_index("child_uuid").join(known[["mat_id", "composition"]])
    here = views.index.isin(ids)
    return {"library": F3.PARENT_LIBRARY, "library_rows": len(library),
            "library_orientations": library["rotation_type"].astype(str).value_counts().to_dict(),
            "views": {"verified": 0, "possible": int(here.sum()), "unknown": int((~here).sum())},
            "families": {"all": int(views["family_id"].nunique()),
                         "possible": int(views.loc[here, "family_id"].nunique())},
            "materials_in_library": int(views.loc[views["mat_id"].astype(str).isin(materials), "mat_id"].nunique()),
            "materials": int(views["mat_id"].nunique()),
            "compositions_in_library": int(views["composition"].isin(compositions).sum()),
            "reading": "the training patterns of the released weights are not published; the simulated structures of "
                       "possible overlaps are in the library they were drawn from, which can only favor FCU-Net"}


def panel_positions(s: Study, part: Part) -> np.ndarray:
    """Positions of the acceptance panel among the detector-training frames, balanced over angles and kinds.

    In every cell of kind, angle and depth one frame is crowded and one is not.

    .. code-block:: python

        len(panel_positions(s, load_part(s, "train", tables=False)))        # 36
    """
    c, chosen = s.cfg["fcunet"]["panel"], []
    accepted, frames = sites_per_frame(part)[0], part.frames
    for kind in KINDS:
        depths = c["thicknesses_A"][kind]
        at = np.flatnonzero((frames["kind"] == kind).to_numpy() & frames["thickness_A"].isin(depths).to_numpy())
        own = frames.iloc[at].assign(frame=np.arange(len(at)))
        sites = pd.DataFrame({"frame": np.repeat(np.arange(len(at)), accepted[at])})
        chosen.append(at[cell_panel(Labels("panel", own, sites, sites[:0], None), depths, int(c["per_cell"]),
                                    c["text"])])
    return np.sort(np.concatenate(chosen))


def labels_at(part: Part, positions: Sequence[int]) -> Labels:
    """The label tables of a few frames of a large part, renumbered from zero.

    .. code-block:: python

        labels_at(train, [4, 9]).references["frame"].unique()        # [0, 1]
    """
    cache = part.labels.cache
    frames = part.frames.iloc[positions].reset_index(drop=True).assign(frame=np.arange(len(positions)))
    ids = pd.CategoricalDtype(frames["frame_id"].to_numpy())

    def table(kind: str, **columns: str) -> pd.DataFrame:
        offsets = np.asarray(cache.array(f"{kind}_offsets"))
        rows = [np.arange(offsets[i], offsets[i + 1]) for i in positions]
        frame, at = np.repeat(np.arange(len(rows), dtype=np.int32), [len(r) for r in rows]), np.concatenate(rows)
        rc = np.asarray(cache.array(f"{kind}_rc")[at])
        return pd.DataFrame({"frame_id": pd.Categorical.from_codes(frame, dtype=ids), "frame": frame,
                             "ordinal": np.concatenate([np.arange(len(r), dtype=np.int32) for r in rows]),
                             "row": rc[:, 0], "col": rc[:, 1],
                             **{k: np.asarray(cache.array(v)[at]) for k, v in columns.items()}})

    return Labels(part.name, frames, table("peak", z="peak_z", I_G="peak_strength"),
                  table("unresolved", reason="unresolved_reason"), cache)


def read_planes(s: Study, frames: pd.DataFrame, keys: Sequence[str], threads: int, purpose: str
                ) -> dict[str, np.ndarray]:
    """Original linear planes of allowed frames, checked against their digests of the integrity scan, and the probes.

    Nothing is clipped, scaled or transposed. ``probe`` holds one plane per stack, ``source`` the file it was read
    from and ``stack`` the number of the stack of each frame.

    .. code-block:: python

        read_planes(s, frames, ("dataMeas", "dataPots"), 16, "fcunet")["probe"].shape
    """
    guard, digest = RotatedGuard.load(s, "eligible"), {"dataMeas": "meas_digest", "dataPots": "pots_digest"}
    out = {k: np.empty((len(frames), *a7.SHAPE), np.float32) for k in keys}
    groups = list(frames.reset_index(drop=True).groupby(["root_key", "rel_path"], sort=False).indices.items())
    probe, stack = np.empty((len(groups), *a7.SHAPE), np.float32), np.empty(len(frames), np.int64)

    def work(number: int) -> None:
        (root, rel), rows = groups[number]
        arrays = guard.read(root, rel, (*keys, "dataProbe"), purpose)
        probe[number], stack[rows] = arrays["dataProbe"], number
        for i in rows:
            row = frames.iloc[i]
            for k in keys:
                plane = np.ascontiguousarray(arrays[k][:, :, int(row["depth_index"])])
                if _plane_digest(plane) != row[digest[k]] or not np.isfinite(plane).all():
                    raise Blocked(f"{row['frame_id']}: {k} differs from the integrity scan or is not finite")
                out[k][i] = plane

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, range(len(groups))))
    return out | {"probe": probe, "stack": stack, "source": np.array([rel for (_, rel), _ in groups])}


def probe_problems(s: Study, frames: pd.DataFrame, planes: Mapping[str, np.ndarray]) -> list[str]:
    """What is wrong with the probe that each frame would get; empty if every probe is its own.

    For every frame the source file, the digest of the probe in the integrity scan and the angle recorded there must
    be those of the frame. The size of the disk must belong to the angle and its centroid to the beam position; both
    are measured on the plane itself, so they do not depend on any record.

    .. code-block:: python

        probe_problems(s, frames, read_planes(s, frames, ("dataMeas",), 8, "fcunet"))        # []
    """
    known = pd.read_parquet(s.layout.manifest / "stack_checks.parquet").set_index("rel_path")
    probe, stack, source = (planes[k] for k in ("probe", "stack", "source"))
    digest, size, centred = [], [], []
    rows, cols = np.indices(a7.SHAPE)
    for plane in probe:
        digest.append(_plane_digest(np.ascontiguousarray(plane)))
        inside = plane > 0.5 * plane.max()
        radius = float(np.hypot(rows - 128, cols - 128)[inside].max()) if inside.any() else np.nan
        size.append(min(ANGLES, key=lambda a: abs(disk_radius_px(a) - radius)) if np.isfinite(radius) else 0)
        try:
            check_probe(plane, float(s.r7["integrity"]["probe_centroid_px"]))
            centred.append(True)
        except ValueError:
            centred.append(False)
    out, scan = [], known.reindex(frames["rel_path"])
    alpha, number = frames["alpha_mrad"].to_numpy(int), np.asarray(stack)
    for text, wrong in (
            ("another file", source[number] != frames["rel_path"].to_numpy(str)),
            ("another digest than the integrity scan", np.array(digest)[number] != scan["probe_digest"].to_numpy(str)),
            ("another angle in the integrity scan", scan["alpha_mrad"].to_numpy() != alpha),
            ("the size of another angle", np.array(size)[number] != alpha),
            ("no centred disk", ~np.array(centred)[number])):
        if wrong.any():
            first = frames["frame_id"].to_numpy(str)[np.flatnonzero(wrong)[0]]
            out.append(f"{int(wrong.sum())} of {len(frames)} probes have {text}, first {first}")
    return out


def probe_report(table: pd.DataFrame, decided: Sequence[int]) -> dict[str, Any]:
    """Gains of the own over the mismatched probe on the whole panel; only the angles in ``decided`` decide.

    ``original`` is the verdict of the rule before its revision, which used all three angles. At 4 mrad the gains are
    also given by thickness and crowding, because their sign follows these and not the correctness of the input.

    .. code-block:: python

        probe_report(table, [1, 2])["angles"]["4"]        # {'frames': 12, 'positive': 5, 'median_gain': -0.01, ...}
    """
    def of(part: pd.DataFrame) -> dict[str, Any]:
        gain = part["probe_gain"]
        return {"frames": len(part), "positive": int((gain > 0).sum()), "positive_fraction": float((gain > 0).mean()),
                "median_gain": float(gain.median())}

    four = table[table["alpha_mrad"] == 4]
    return {"decided_by": [int(a) for a in decided], "angles": {str(int(a)): of(g) for a, g in table.groupby(
        "alpha_mrad")}, "all": of(table), "at_4_mrad": {name: [dict(zip(keys, k, strict=True)) | of(g)
                                                               for k, g in four.groupby(keys)] for name, keys in {
            "thickness": ["kind", "thickness_A"], "crowding": ["kind", "crowded"],
            "thickness_and_crowding": ["kind", "thickness_A", "crowded"]}.items()}}


def judged(s: Study, record: Mapping[str, Any], table: pd.DataFrame, problems: Sequence[str] = ()) -> dict[str, Any]:
    """The acceptance record with the two probe checks on ``fcunet.probe_angles`` and what follows from all checks.

    The probe decision needs all panel frames of these angles, more than half of the gains positive and a positive
    median at each of them, and at least 75% positive gains together. ``problems`` are those of
    :func:`probe_problems`. ``contract_passed``: every check of the release and its input holds; only then a
    comparison gets a verdict.
    ``usable``: at most the :data:`PROBE_CHECKS` failed. Then inputs, axes and model are right, but the maps agree no
    better with the target than those made with the probe of another angle; the numbers are shown without a verdict.

    .. code-block:: python

        judged(s, *acceptance(s, panel, reference, None, labels, records))["usable"]
    """
    a, checks = s.r3["fcunet"]["accept"], {k: dict(v) for k, v in record["checks"].items()}
    c, angles = s.cfg["fcunet"]["panel"], list(s.cfg["fcunet"]["probe_angles"])
    expected = int(c["per_cell"]) * sum(len(v) for v in c["thicknesses_A"].values())
    own = table[table["alpha_mrad"].isin(angles) & np.isfinite(table["probe_gain"])]
    positive, gains = (own["probe_gain"] > 0).groupby(own["alpha_mrad"]).mean(), own.groupby("alpha_mrad")["probe_gain"]
    complete = gains.size().reindex(angles, fill_value=0).eq(expected).all()
    share, report = float((own["probe_gain"] > 0).mean()), probe_report(table, angles)
    report["original"] = {"passed": all(checks[k]["passed"] for k in PROBE_CHECKS), "angles": list(ANGLES)}
    checks["correct_probe_fraction"] |= {"value": share, "passed": bool(
        complete and share >= a["correct_probe_fraction"])}
    checks["correct_probe_each_angle"] |= {"value": {str(k): float(v) for k, v in positive.items()}, "passed": bool(
        complete and (positive > a["correct_probe_each_angle"]).all() and (gains.median() > 0).all())}
    checks[IDENTITY] = {"value": list(problems), "limit": [], "passed": not problems}
    failed = [k for k, v in checks.items() if k not in PORT_CHECKS and not v["passed"]]
    return dict(record) | {
        "checks": checks, "probe_angles": angles, "probe": report, "contract_passed": not failed,
        "usable": set(failed) <= set(PROBE_CHECKS), "port_passed": all(checks[k]["passed"] for k in PORT_CHECKS
                                                                       if k in checks)}


def prepare(s: Study, workers: int, pool: Executor | None = None) -> dict[str, Any]:
    """Verify the pinned archive, export its weights, run the released model on the panel and judge the input contract.

    A failed contract is a result, not an error: it leaves the FCU-Net comparisons without a verdict.

    .. code-block:: python

        prepare(s, workers=128)["contract_passed"]
    """
    done = receipt(s, "fcunet-reference", hashes=True)
    if done is not None:
        return done["record"]
    root, f, sha = s.layout.fcunet, s.r3["fcunet"], s.cfg["fcunet"]["zip_sha256"]
    if f["zip_sha256"] != sha:
        raise Blocked("the pinned FCU-Net archives of the two configurations differ")
    root.mkdir(parents=True, exist_ok=True)
    archive = F3.verify_archive(s)
    write_json(root / "overlap.json", overlap(s, pd.read_parquet(s.layout.manifest / "primary.parquet")))
    F3.run_tf(s, "weights", root / "weights.npz")
    train = load_part(s, "train", tables=False)
    positions = panel_positions(s, train)
    labels = labels_at(train, positions)
    raw = read_planes(s, labels.frames, ("dataMeas", "dataPots"), 16, "fcunet")
    probe, angle = raw["probe"][raw["stack"]], labels.frames["alpha_mrad"].to_numpy(int)
    other = {a: probe[np.flatnonzero(angle == a)[0]] for a in ANGLES}
    ids = labels.frames["frame_id"].to_numpy(str)
    panel = {"frame_id": ids, "position": positions, "meas": raw["dataMeas"], "probe": probe, "pots": raw["dataPots"],
             "wrong_probe": np.stack([other[WRONG_ALPHA[a]] for a in angle])}
    np.savez(root / "panel.npz", **panel)
    merged, records = _reference(s, panel, workers)
    np.savez(root / "reference.npz", frame_id=ids, **merged)
    checks, table = acceptance(s, panel, merged, None, labels, records, pool)
    table = described(table, labels)
    table.to_csv(root / "contract_panel.csv", index=False)
    problems = probe_problems(s, labels.frames, raw)
    checks = judged(s, checks, table, problems)
    record = {"archive": archive, **{k: checks[k] for k in ("contract_passed", "usable", "probe_angles", "probe",
                                                            "checks")},
              "registration": checks["registration"], "tensorflow": records,
              "panel": {"frames": len(ids), "source": "detector training",
                        "frame_ids_sha256": json_sha256(ids.tolist()),
                        "per_kind_angle": {f"{k} {a}": int(n) for (k, a), n in labels.frames.groupby(
                            ["kind", "alpha_mrad"]).size().items()}},
              "cpu_seconds_per_pass": float(np.median([r["seconds_per_pass_median"] for r in records])),
              "cpu_threads_per_process": F3.TF_THREADS}
    write_receipt(s, "fcunet-reference", "fcunet", [root / n for n in (
        "weights.npz", "panel.npz", "reference.npz", "overlap.json", "contract_panel.csv")], record,
        after=["labels", "inputs"])
    return record


def described(table: pd.DataFrame, labels: Labels) -> pd.DataFrame:
    """The contract table with the kind, the accepted sites and the crowding of every panel frame.

    A cell of kind, angle and thickness holds as many frames from its most crowded quarter as from the rest, so the
    crowded ones are its upper half.

    .. code-block:: python

        described(table, labels)[["kind", "accepted", "crowded"]]
    """
    count = np.bincount(labels.references["frame"].to_numpy(), minlength=len(labels.frames))
    table = table.assign(kind=labels.frames["kind"].to_numpy(str), accepted=count)
    cell = table.groupby(["kind", "alpha_mrad", "thickness_A"])["accepted"]
    return table.assign(crowded=(cell.rank(method="first") > cell.transform("size") / 2).to_numpy())


def _reference(s: Study, panel: Mapping[str, np.ndarray], workers: int
               ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """The released TensorFlow model on the panel, in parallel processes."""
    root, n = s.layout.fcunet, len(panel["frame_id"])
    shards, repeats = F3._shards(n, workers), int(s.r3["fcunet"]["accept"]["repeats"])
    for k, part in enumerate(shards):
        np.savez(root / f"panel_{k}.npz", **{name: panel[name][part] for name in ("frame_id", "meas", "probe",
                                                                                 "wrong_probe")})
    with ThreadPoolExecutor(len(shards)) as threads:
        list(threads.map(lambda k: F3.run_tf(s, "reference", root / f"reference_{k}.npz", root / f"panel_{k}.npz",
                                             repeats), range(len(shards))))
    merged: dict[str, np.ndarray] = {}
    records = []
    for k, part in enumerate(shards):
        with np.load(root / f"reference_{k}.npz") as z:
            for name in ("mean", "std", "wrong_mean", "plain", "wrong_plain"):
                merged.setdefault(name, np.empty((n, *z[name].shape[1:]), np.float32))[part] = z[name]
        records.append(read_json(root / f"reference_{k}.json"))
        for suffix in (f"panel_{k}.npz", f"reference_{k}.npz", f"reference_{k}.json", f"reference_{k}.log"):
            (root / suffix).unlink(missing_ok=True)
    return merged, records


def prepare_planes(s: Study, workers: int) -> dict[str, Any]:
    """Raw measured planes and aligned vacuum probes of the scored frames in two files, so that no GPU waits for them.

    .. code-block:: python

        prepare_planes(s, workers=64)["frames"]        # 5550
    """
    done = receipt(s, "fcunet-planes")
    if done is not None:
        return done["record"]
    root, frames = s.layout.fcunet, pd.read_parquet(s.layout.manifest / "primary.parquet")
    root.mkdir(parents=True, exist_ok=True)
    raw = read_planes(s, frames, ("dataMeas",), workers, "fcunet")
    np.save(root / "meas.npy", raw["dataMeas"])
    np.savez(root / "probes.npz", probe=raw["probe"], stack=raw["stack"], source=raw["source"])
    record = {"frames": len(frames), "stacks": len(raw["probe"]), "probe_problems": probe_problems(s, frames, raw)}
    write_receipt(s, "fcunet-planes", "fcunet", [root / "meas.npy", root / "probes.npz"], record, after=["labels"])
    return record


# ---------------------------------------------------------------------------------------------------------------------
# The GPU
# ---------------------------------------------------------------------------------------------------------------------


def contract(s: Study) -> bool:
    """Whether the released model passed its input contract on the rotated panel (judged in Run 1).

    .. code-block:: python

        contract(s)
    """
    return bool(finished(s.first, "fcunet-reference")["record"]["contract_passed"])


def panel_seconds(s: Study, device: str, batches: int = 4) -> float:
    """Seconds per frame of the port on the detector-training panel, from host memory to averaged maps in host memory.

    The panel is repeated until the batches are full. Nothing is written.

    .. code-block:: python

        panel_seconds(s, "cuda")
    """
    root = s.first.layout.fcunet
    net, times = FCUNet.from_weights(root / "weights.npz").to(device), []
    with np.load(root / "panel.npz") as z:
        rows = np.resize(np.arange(len(z["frame_id"])), BATCH)
        meas, probe, ids = z["meas"][rows], z["probe"][rows], z["frame_id"][rows].tolist()
    for _ in range(batches):
        start = time.perf_counter()
        average_passes(net, *(torch.from_numpy(v).to(device) for v in (meas, probe)), ids,
                       int(s.r3["fcunet"]["passes"]))[0].cpu().numpy()
        times.append((time.perf_counter() - start) / BATCH)
    return max(times[1:])


def port_maps(s: Study, device: str) -> dict[str, Any]:
    """Five-pass averages of the port on all scored frames, and in Run 1 its maps on the acceptance panel.

    .. code-block:: python

        port_maps(s, "cuda")["seconds_per_frame"]
    """
    root, first = s.layout.fcunet, s.first.layout.fcunet
    done = receipt(s, "fcunet-maps")
    if done is not None:
        return done["record"]
    finished(s, "fcunet-planes")
    finished(s.first, "fcunet-reference")
    net = FCUNet.from_weights(first / "weights.npz").to(device)
    before = json_sha256(F3._state(net))
    outputs = []
    if s.mode == "compare":
        with np.load(root / "panel.npz") as z:
            panel = {k: z[k] for k in z.files}
        port = F3.port_on_panel(s, net, panel, device)
        np.savez(root / "panel_port.npz", **port)
        outputs.append(root / "panel_port.npz")
    meas = np.load(root / "meas.npy", mmap_mode="r")
    with np.load(root / "probes.npz") as z:
        probes, stack = torch.from_numpy(z["probe"]).to(device), z["stack"]
    ids = pd.read_parquet(s.layout.manifest / "primary.parquet", columns=["frame_id"])["frame_id"].tolist()
    n, passes = len(ids), int(s.r3["fcunet"]["passes"])
    maps, spread = np.empty((n, *a7.SHAPE), np.float32), np.empty((n, 3))
    starts = list(range(0, n, BATCH))
    started = time.time()
    with ThreadPoolExecutor(2) as reader:
        ahead = [reader.submit(lambda a: torch.from_numpy(np.array(meas[a:min(a + BATCH, n)])), a) for a in starts]
        for a, waiting in zip(starts, ahead, strict=True):
            x = waiting.result().to(device)
            mean, std = average_passes(net, x, probes[torch.from_numpy(stack[a:a + len(x)])], ids[a:a + len(x)], passes)
            maps[a:a + len(x)] = mean.cpu().numpy()
            spread[a:a + len(x)] = torch.stack([v.double().square().mean(dim=(1, 2)).sqrt() for v in (mean, std)] + [
                mean.double().amax(dim=(1, 2))], dim=1).cpu().numpy()
    seconds = (time.time() - started) / max(n, 1)
    if json_sha256(F3._state(net)) != before:
        raise RuntimeError("inference changed the FCU-Net weights")
    record = _save_maps(s, "maps", maps, spread, {
        "seconds_per_frame": seconds, "device": torch.cuda.get_device_name() if device.startswith("cuda") else device,
        "weights_unchanged": True, "seeds": {
            "rule": "SHA-256 of 'round3-fcunet:<frame_id>:<repeat>:<pass>' (first 8 bytes) mod 2^31 - 1, repeat 0",
            "example": [pass_seed(ids[0], 0, k) for k in range(passes)]}})
    write_receipt(s, "fcunet-maps", "fcunet", [*outputs, root / "maps.npy", root / "maps_spread.parquet"], record,
                  after=["fcunet-planes", *(["fcunet-reference"] if s.mode == "compare" else [])])
    return record


def _save_maps(s: Study, name: str, maps: np.ndarray, spread: np.ndarray, record: dict[str, Any]) -> dict[str, Any]:
    root = s.layout.fcunet
    np.save(root / f"{name}.npy", maps)
    table = pd.DataFrame(spread, columns=["map_rms", "pass_std_rms", "map_max"])
    atomic_parquet(table, root / f"{name}_spread.parquet")
    return record | {"frames": len(maps), "passes": int(s.r3["fcunet"]["passes"]),
                     "median_pass_std_over_rms": float((table["pass_std_rms"] / table["map_rms"]).median())}


@torch.no_grad()
def latency(s: Study, device: str, batches: Sequence[int], rounds: int) -> list[dict[str, Any]]:
    """Milliseconds per frame of the port from raw planes in host memory to averaged maps in host memory.

    .. code-block:: python

        latency(s, "cuda", [1, 32], 5)[0]["network_ms"]
    """
    root, cuda, rows = s.layout.fcunet, device.startswith("cuda"), []
    net = FCUNet.from_weights(s.first.layout.fcunet / "weights.npz").to(device)
    meas = np.array(np.load(root / "meas.npy", mmap_mode="r")[:max(batches)])
    with np.load(root / "probes.npz") as z:
        probe = z["probe"][z["stack"][:len(meas)]]
    ids = pd.read_parquet(s.layout.manifest / "primary.parquet", columns=["frame_id"])["frame_id"].tolist()
    for n in batches:
        n, times = min(int(n), len(meas)), []
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for _ in range(rounds + 1):
            t0 = time.perf_counter()
            average_passes(net, *(torch.from_numpy(v[:n]).to(device) for v in (meas, probe)), ids[:n],
                           int(s.r3["fcunet"]["passes"]))[0].cpu().numpy()
            times.append((time.perf_counter() - t0) / n)
        rows.append({"batch": n, "network_ms": 1e3 * float(np.median(times[1:])),
                     "peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# After the GPU
# ---------------------------------------------------------------------------------------------------------------------


def accept(s: Study, pool: Executor | None) -> dict[str, Any]:
    """The route of the maps: ``gpu``, ``cpu`` if the port failed, or ``blocked`` if FCU-Net cannot be used at all.

    ``contract_passed`` of the record tells separately whether its comparisons may get a verdict.

    .. code-block:: python

        accept(s, pool)["route"]
    """
    if s.mode == "confirm":
        return finished(s.first, "fcunet-acceptance")["record"]
    done = receipt(s, "fcunet-acceptance", hashes=True)
    if done is not None:
        return done["record"]
    root, reference = s.layout.fcunet, finished(s, "fcunet-reference", hashes=True)["record"]
    scored = finished(s, "fcunet-planes")["record"]["probe_problems"]
    after = ["fcunet-reference", "fcunet-planes"]
    if not reference["usable"] or scored:
        checks = {k: dict(v) for k, v in reference["checks"].items()}
        checks[IDENTITY] = {"value": [*checks[IDENTITY]["value"], *scored], "limit": [],
                            "passed": checks[IDENTITY]["passed"] and not scored}
        record: dict[str, Any] = {"route": "blocked", "checks": checks, "probe": reference["probe"],
                                  "contract_passed": reference["contract_passed"] and not scored}
    else:
        finished(s, "fcunet-maps", hashes=True)
        after.append("fcunet-maps")
        panel, ref, port = ({k: z[k] for k in z.files} for z in map(np.load, (
            root / "panel.npz", root / "reference.npz", root / "panel_port.npz")))
        labels = labels_at(load_part(s, "train", tables=False), panel["position"].tolist())
        if labels.frames["frame_id"].tolist() != panel["frame_id"].tolist():
            raise RuntimeError("the FCU-Net panel belongs to other frames")
        found, table = acceptance(s, panel, ref, port, labels, reference["tensorflow"], pool)
        record = judged(s, found, described(table, labels), reference["checks"][IDENTITY]["value"])
        record["route"] = "blocked" if not record["usable"] else "gpu" if record["port_passed"] else "cpu"
    record["failed"] = [k for k, v in record["checks"].items() if not v["passed"]]
    write_json(root / "acceptance.json", record)
    write_receipt(s, "fcunet-acceptance", "fcunet", [root / "acceptance.json"], record, after=after)
    return record


def eligible(s: Study) -> bool:
    """Whether comparisons with FCU-Net may get a verdict: every check of Run 1 holds, also on the present frames.

    .. code-block:: python

        eligible(s)
    """
    return finished(s.first, "fcunet-acceptance")["record"]["contract_passed"] and \
        not finished(s, "fcunet-planes")["record"]["probe_problems"]


def cpu_maps(s: Study, workers: int) -> str:
    """The CPU route: five-pass averages of the released TensorFlow model itself, in parallel processes.

    Its dropout has no seed, so the passes are independent but not repeatable; the maps are stored and used once.
    Finished shards are kept, so a repeated job goes on where the last one ended. Returns the name of the receipt.

    .. code-block:: python

        cpu_maps(s, 128)        # 'fcunet-maps-cpu'
    """
    name, root = "fcunet-maps-cpu", s.layout.fcunet
    if receipt(s, name) is not None:
        return name
    finished(s, "fcunet-planes", hashes=True)
    meas = np.load(root / "meas.npy", mmap_mode="r")
    with np.load(root / "probes.npz") as z:
        probe, stack = z["probe"], z["stack"]
    ids, size = np.arange(len(meas)).astype(str), 25
    shards = [slice(a, min(a + size, len(meas))) for a in range(0, len(meas), size)]

    def work(k: int) -> None:
        source, out = root / f"cpu_in_{k}.npz", root / f"cpu_out_{k}.npz"
        if not out.with_suffix(".json").is_file():
            np.savez(source, frame_id=ids[shards[k]], meas=meas[shards[k]], probe=probe[stack[shards[k]]])
            F3.run_tf(s, "average", out, source)
            source.unlink()

    with ThreadPoolExecutor(max(1, workers // F3.TF_THREADS)) as threads:
        list(threads.map(work, range(len(shards))))
    maps, spread = np.empty(meas.shape, np.float32), np.empty((len(meas), 3))
    for k, part in enumerate(shards):
        with np.load(root / f"cpu_out_{k}.npz") as z:
            maps[part] = z["mean"]
            spread[part] = np.column_stack([*(np.sqrt((z[n].astype(np.float64) ** 2).mean(axis=(1, 2)))
                                              for n in ("mean", "std")), z["mean"].max(axis=(1, 2))])
    record = _save_maps(s, "maps_cpu", maps, spread, {"device": "cpu", "seeds": {
        "rule": "the released dropout has no seed; the passes cannot be repeated"}})
    write_receipt(s, name, "fcunet", [root / "maps_cpu.npy", root / "maps_cpu_spread.parquet"], record,
                  after=["fcunet-planes"])
    for k in range(len(shards)):
        for suffix in (".npz", ".json", ".log"):
            (root / f"cpu_out_{k}{suffix}").unlink(missing_ok=True)
    return name


def detections(s: Study, workers: int, pool: Executor | None) -> pd.DataFrame | None:
    """Every maximum of the averaged maps with all native scores, or ``None`` if the comparison is blocked.

    .. code-block:: python

        detections(s, 128, pool)[["height", "relative", "contrast", "suppressor_2", "suppressor_3"]]
    """
    route = accept(s, pool)["route"]
    if route == "blocked":
        return None
    path = s.layout.fcunet / "maxima.parquet"
    if receipt(s, "fcunet-maxima") is not None:
        return pd.read_parquet(path)
    source = "fcunet-maps" if route == "gpu" else cpu_maps(s, workers)
    finished(s, source, hashes=True)
    maps = np.load(s.layout.fcunet / ("maps.npy" if route == "gpu" else "maps_cpu.npy"), mmap_mode="r")
    alphas = pd.read_parquet(s.layout.manifest / "primary.parquet", columns=["alpha_mrad"])["alpha_mrad"].to_numpy()
    started = time.time()
    table = maxima_of_maps(s, maps, alphas, pool)
    write_table(path, table)
    write_receipt(s, "fcunet-maxima", "fcunet", [path], {
        "rows": len(table), "frames": len(maps), "route": route, "sha256": sha256_file(path),
        "seconds": time.time() - started}, after=[source])
    return table


__all__ = ["accept", "contract", "cpu_maps", "described", "detections", "eligible", "judged", "labels_at", "latency",
           "overlap", "panel_positions", "panel_seconds", "port_maps", "prepare", "prepare_planes", "probe_problems",
           "probe_report", "read_planes"]
