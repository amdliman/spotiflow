"""May an archived Round 5 B0 fit stand for MS4? Every condition is checked per seed and recorded.

The record checks read files only. The live checks compare the two implementations on the same examples (outputs, loss,
gradients, one optimizer step) and the archived weights with the proposals that Round 5 saved for fixed validation
frames. An archived fit is used only if all of them pass; otherwise MS4 is trained again for that seed.

.. code-block:: python

    check_seed(s, old, 0, data, "cpu", pool)["accepted"]
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.spatial import cKDTree

from bragg_spotiflow.config import json_sha256, read_json, sha256_file
from bragg_spotiflow.round2.training import atomic_torch_save
from bragg_spotiflow.round3.scoring import frame_bounds
from bragg_spotiflow.round5 import settings as R5
from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.round5.training import Arm, FitData
from bragg_spotiflow.round5.training import fit_signature as signature5
from bragg_spotiflow.round6.network import LEVELS
from bragg_spotiflow.round6.predict import load_model, write_proposals
from bragg_spotiflow.round6.settings import Settings, utc
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.train import configure_determinism, epoch_order


def archive_files(old: R5.Settings, name: str, seed: int, epoch: int) -> dict[str, Path]:
    """Files of an archived fit that a reuse depends on.

    .. code-block:: python

        archive_files(old, "B0", 0, 4)["checkpoint"]
    """
    folder = old.layout.fits / R5.fit_name(name, seed)
    path = folder / "epochs" / f"e{epoch:03d}.pt"
    return {"checkpoint": path, "sidecar": path.with_suffix(".json"), "fit": folder / "fit.json",
            "done": folder / "done.json", "history": folder / "history.csv",
            "proposals": old.layout.proposals / f"{R5.fit_name(name, seed)}_validation.parquet"}


def record_checks(s: Settings, old: R5.Settings, seed: int, data: FitData, numerics: Mapping[str, Any]
                  ) -> dict[str, dict[str, Any]]:
    """Conditions on the files of an archived fit: name -> ``passed``, ``expected``, ``found``.

    .. code-block:: python

        all(c["passed"] for c in record_checks(s, old, 0, data, numerics).values())
    """
    name, epochs = s.r6["round5"]["archived_system"], int(s.r6["full_epochs"])
    files = archive_files(old, name, seed, epochs)
    out: dict[str, dict[str, Any]] = {}
    blocks = [k for k in s.v2 if k not in ("paths", "environment") and not k.startswith("_")]

    def note(key: str, expected: Any, found: Any) -> None:
        out[key] = {"passed": expected == found, "expected": expected, "found": found}

    missing = [k for k, p in files.items() if not p.is_file()]
    note("files present", [], missing)
    if missing:
        return out
    fit, done, sidecar = (read_json(files[k]) for k in ("fit", "done", "sidecar"))
    n, eff = len(data.train), int(s.v2["train"]["effective_batch"])
    per_epoch = n // eff
    note("checkpoint hash", sidecar["sha256"], sha256_file(files["checkpoint"]))
    unit = R5.receipt(old, f"fit-{R5.fit_name(name, seed)}-e{epochs}", hashes=True)
    note("Round 5 receipt valid under the present Round 5 configuration and training code", True, unit is not None)
    proposals = R5.receipt(old, f"proposals-{R5.fit_name(name, seed)}-validation")
    note("Round 5 validation proposals valid", True, proposals is not None)
    # The configuration of the fit itself: network, loss, optimizer, inputs, split and horizon.
    note("fit signature", signature5(old, name, seed, data), done["signature"])
    note("sidecar signature", done["signature"], sidecar["signature"])
    note("data digests", data.signature, fit["data"])
    note("training rows", n, fit["train_frames"])
    note("complete", ["complete", epochs, epochs * per_epoch], [done["status"], done["epochs_completed"],
                                                                done["update"]])
    note("horizon", epochs * per_epoch, fit["horizon"])
    note("final update of the checkpoint", epochs * per_epoch, sidecar["update"])
    note("numerics", dict(numerics), done["numerics"])
    note("Round 6 training configuration", json_sha256([{k: old.v2[k] for k in blocks}, old.r4["conditioning"]]),
         json_sha256([{k: s.v2[k] for k in blocks}, s.r4["conditioning"]]))
    arm = GridArm(s, "MS4", seed, 1, "cpu")
    note("initialization", arm.init, done["init"])
    note("parameters", sum(p.numel() for p in arm.model.parameters()), fit["parameters"])
    orders = {str(e): json_sha256(epoch_order(s.v2, seed, e, n).tolist()) for e in range(epochs)}
    note("example orders", orders, done["orders"])
    row = pd.read_csv(files["history"]).iloc[-1]
    note("last logged update", epochs * per_epoch, int(row["update"]))
    return out


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    scale = float(a.abs().max())
    return float((a - b).abs().max()) / scale if scale > 0 else float((a - b).abs().max())


def step_parity(s: Settings, seed: int, data: FitData, device: str, weights: Path | None = None) -> dict[str, float]:
    """Largest relative differences between the Round 5 step and the MS4 step on one training microbatch.

    Compared: all outputs, every loss term, the gradients and the weights and running statistics after one optimizer
    step, from the initialization or from the archived ``weights``.

    .. code-block:: python

        step_parity(s, 0, data, "cpu")["gradients"]        # 0.0
    """
    order = epoch_order(s.v2, seed, 0, len(data.train))[:int(s.v2["train"]["microbatch"])]
    batch = collate([data.train[int(k)] for k in order])
    name = s.r6["round5"]["archived_system"]
    old, new = Arm(s, name, seed, 100, device), GridArm(s, "MS4", seed, 100, device)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
        old.model.load_state_dict(state)
        new.model.load_state_dict(state)
    out = {}
    with torch.no_grad():
        a, b = (arm.model.eval() and arm.forward(arm.to_device(batch)) for arm in (old, new))
        out["outputs"] = max(_relative(x, y) for x, y in zip([*a["heatmaps"], a["flow"]], [*b["heatmaps"], b["flow"]],
                                                              strict=True))
    old.model.train()
    new.model.train()
    la, lb = old.step([batch], 0, 0), new.step([batch], 0)
    pairs = {"loss": (la["loss"], lb["loss"]), "flow": (la["flow"], lb["flow"]),
             **{f"heatmap_lv{k}": (la[f"heatmap_lv{k}"], lb[f"raw_{256 >> k}"] / 4**k) for k in range(LEVELS)}}
    out["losses"] = max(abs(x - y) / max(abs(x), 1e-30) for x, y in pairs.values())
    ga, gb = ({k: p.grad for k, p in arm.model.named_parameters() if p.grad is not None} for arm in (old, new))
    if ga.keys() != gb.keys():
        raise RuntimeError("the two implementations train different parameters")
    out["gradients"] = max(_relative(ga[k], gb[k]) for k in ga)
    sa, sb = old.model.state_dict(), new.model.state_dict()
    out["weights after one step"] = max(_relative(sa[k].float(), sb[k].float()) for k in sa)
    return out


def recorded_frames(path: Path, positions: np.ndarray) -> pd.DataFrame:
    """Rows of a proposal table that belong to a few frames, renumbered in their order; reads only matching blocks.

    .. code-block:: python

        recorded_frames(path, np.array([3, 9]))["frame"].unique()      # [0, 1]
    """
    columns = ["frame", "site", "anchor_row", "anchor_col", "row", "col", "score", "suppressor_2"]
    table = pq.read_table(path, columns=columns, filters=[("frame", "in", list(map(int, positions)))]).to_pandas()
    lookup = {int(p): k for k, p in enumerate(positions)}
    return table.assign(frame=table["frame"].map(lookup)).sort_values(["frame", "site"]).reset_index(drop=True)


def compare_proposals(recorded: pd.DataFrame, now: pd.DataFrame, n_frames: int, moved_px: float) -> dict[str, float]:
    """Agreement of two proposal tables of the same frames: shared anchors, logits, positions and suppression.

    Positions are judged by the share of shared maxima that moved by more than ``moved_px``: the refinement picks one
    of several nearly equal flow vectors, so rounding alone can move single maxima by a whole pixel.

    .. code-block:: python

        compare_proposals(a, b, 96, 0.05)["common_anchors"]       # 1.0
    """
    shared = total = suppression = 0
    logits, moves = [np.zeros(0)], [np.zeros(0)]
    for (a, b), (c, d) in zip(frame_bounds(recorded["frame"].to_numpy(), n_frames),
                              frame_bounds(now["frame"].to_numpy(), n_frames), strict=True):
        x, y = recorded.iloc[a:b], now.iloc[c:d]
        total += len(x) + len(y)
        if not len(x) or not len(y):
            continue
        distance, at = cKDTree(y[["anchor_row", "anchor_col"]].to_numpy(np.float64)).query(
            x[["anchor_row", "anchor_col"]].to_numpy(np.float64))
        same = distance == 0
        shared += 2 * int(same.sum())
        if same.any():
            u, v = x[same], y.iloc[at[same]]
            logits.append(np.abs(u["score"].to_numpy(np.float64) - v["score"].to_numpy(np.float64)))
            moves.append(np.hypot(*(u[["row", "col"]].to_numpy(np.float64) - v[["row", "col"]].to_numpy(np.float64)).T))
            suppression += int(((u["suppressor_2"].to_numpy() < 0) != (v["suppressor_2"].to_numpy() < 0)).sum())
    logit, move = np.concatenate(logits), np.concatenate(moves)
    return {"recorded_maxima": len(recorded), "maxima": len(now), "common_anchors": shared / total if total else 1.0,
            "median_logit_difference": float(np.median(logit)) if len(logit) else 0.0,
            "largest_logit_difference": float(logit.max(initial=0.0)),
            "moved_share": float((move > moved_px).mean()) if len(move) else 0.0,
            "largest_position_difference_px": float(move.max(initial=0.0)), "changed_suppression": suppression}


def prediction_parity(s: Settings, old: R5.Settings, seed: int, assets: Any, device: str, pool: Executor | None,
                      positions: np.ndarray) -> dict[str, float]:
    """The archived weights under the Round 6 inference path against the proposals that Round 5 saved.

    .. code-block:: python

        prediction_parity(s, old, 0, assets, "cuda", pool, positions)["common_anchors"]
    """
    files = archive_files(old, s.r6["round5"]["archived_system"], seed, int(s.r6["full_epochs"]))
    model = load_model(files["checkpoint"], s, seed, device)
    path = s.layout.diagnostics / f"reuse_B0-s{seed}_{device.partition(':')[0]}.parquet"
    alphas = assets.frames("validation")["alpha_mrad"].to_numpy(np.float64)
    write_proposals(s, model, assets.inputs("validation"), alphas, device, pool, path, positions)
    result = compare_proposals(recorded_frames(files["proposals"], positions), pd.read_parquet(path), len(positions),
                               float(s.r6["reuse"]["moved_px"]))
    path.unlink()
    return result | {"frames": len(positions)}


def check_seed(s: Settings, old: R5.Settings, seed: int, data: FitData, assets: Any, device: str,
               pool: Executor | None, positions: np.ndarray, earlier: Mapping[str, Any] | None = None
               ) -> dict[str, Any]:
    """All checks of one seed; ``accepted`` only if every one passes.

    ``earlier`` is the accepted record of the CPU check: the GPU job repeats the live checks and only the hash of the
    checkpoint among those on files. The recorded predictions come from a GPU, so only the GPU job applies the strict
    limits of ``reuse.limits``; the CPU preview catches wrong weights, inputs or decoding.

    .. code-block:: python

        check_seed(s, old, 0, data, assets, "cuda", pool, positions)["accepted"]
    """
    t = s.r6["reuse"]
    numerics = configure_determinism(s.v2)
    if earlier is None:
        checks = record_checks(s, old, seed, data, numerics)
    else:
        path = archive_files(old, s.r6["round5"]["archived_system"], seed, int(s.r6["full_epochs"]))["checkpoint"]
        expected = earlier["checks"]["checkpoint hash"]["found"]
        checks = {"checkpoint hash": {"passed": sha256_file(path) == expected, "expected": expected,
                                      "found": sha256_file(path)}}
    live: dict[str, Any] = {}
    if all(c["passed"] for c in checks.values()):
        weights = archive_files(old, s.r6["round5"]["archived_system"], seed, int(s.r6["full_epochs"]))["checkpoint"]
        for label, path in (("initial", None), ("final", weights)):
            live[f"step parity, {label} weights"] = difference = step_parity(s, seed, data, device, path)
            worst = max(difference.values())
            checks[f"step parity, {label} weights"] = {"passed": worst <= float(t["relative_tolerance"]),
                                                       "expected": float(t["relative_tolerance"]), "found": worst}
        live["recorded predictions"] = p = prediction_parity(s, old, seed, assets, device, pool, positions)
        most = t["limits"][device.partition(":")[0]]
        for key, limit, passed in (
                ("common_anchors", most["min_common_anchors"], p["common_anchors"] >= most["min_common_anchors"]),
                ("largest_logit_difference", most["max_logit_difference"],
                 p["largest_logit_difference"] <= most["max_logit_difference"]),
                ("moved_share", most["max_moved_share"], p["moved_share"] <= most["max_moved_share"])):
            checks[f"recorded predictions: {key}"] = {"passed": bool(passed), "expected": limit, "found": p[key]}
    failed = [k for k, c in checks.items() if not c["passed"]]
    return {"seed": int(seed), "device": device, "utc": utc(), "accepted": not failed, "failed": failed,
            "checks": checks, "live": live}


def adopt(s: Settings, old: R5.Settings, seed: int, record: Mapping[str, Any]) -> Path:
    """Register an accepted archived fit as ``MS4-s<seed>``: a copy of its final checkpoint with its origin.

    Raises
    ------
    RuntimeError
        If the checks of this seed did not all pass.

    .. code-block:: python

        adopt(s, old, 0, reuse["seeds"]["0"])
    """
    from bragg_spotiflow.config import write_json
    from bragg_spotiflow.model import state_sha256
    from bragg_spotiflow.round6.predict import detector_model
    from bragg_spotiflow.round6.training import captured_epochs

    if not record["accepted"]:
        raise RuntimeError(f"B0-s{seed} did not pass the reuse checks: {record['failed']}")
    name, epochs = s.r6["round5"]["archived_system"], int(s.r6["full_epochs"])
    source, folder = old.layout.fits / R5.fit_name(name, seed), s.layout.fits / f"MS4-s{seed}"
    done, fit = read_json(source / "done.json"), read_json(source / "fit.json")
    origin = {"experiment": old.layout.root.name, "fit": R5.fit_name(name, seed), "folder": str(source)}
    for epoch in captured_epochs(s, epochs):
        path = source / "epochs" / f"e{epoch:03d}.pt"
        if not path.is_file() or read_json(path.with_suffix(".json"))["sha256"] != sha256_file(path):
            continue                       # only the last one is needed; earlier ones feed the examples
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        model = detector_model(s, seed)
        model.load_state_dict(state)
        target = folder / "epochs" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch_save({"model": state, "name": "MS4", "seed": seed, "origin": origin}, target)
        write_json(target.with_suffix(".json"), {
            "sha256": sha256_file(target), "epoch": epoch, "bytes": target.stat().st_size,
            "update": epoch * done["updates_per_epoch"], "detector_sha256": state_sha256(model),
            "archived_sha256": sha256_file(path), "signature": done["signature"]})
    write_json(folder / "fit.json", fit | {"name": "MS4", "archived": origin, "path": None,
                                           "coefficients": {str(k): v for k, v in s.r6["systems"]["MS4"].items()}})
    write_json(folder / "done.json", done | {"name": "MS4", "archived": origin})
    pd.read_csv(source / "history.csv").pipe(translate_history).to_csv(folder / "history.csv", index=False)
    for capture in sorted((source / "captures").glob("*.npz")):
        target = folder / "captures" / capture.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(capture.read_bytes())
    return folder / "epochs" / f"e{epochs:03d}.pt"


def translate_history(table: pd.DataFrame) -> pd.DataFrame:
    """A Round 5 learning curve under the Round 6 column names: raw losses per output, auxiliary sum, reference.

    .. code-block:: python

        translate_history(pd.read_csv("history.csv"))["train_raw_128"]
    """
    out = table[["epoch", "update", "lr", "train_seconds_cumulative"]].copy()
    for part in ("train", "val"):
        for k in range(LEVELS):
            out[f"{part}_raw_{256 >> k}"] = table[f"{part}_heatmap_lv{k}"] * 4**k     # logged with its 4^-level
        out[f"{part}_flow"], out[f"{part}_heatmap"] = table[f"{part}_flow"], table[f"{part}_heatmap"]
        out[f"{part}_auxiliary"] = table[f"{part}_heatmap"] - table[f"{part}_heatmap_lv0"]
        out[f"{part}_reference"], out[f"{part}_loss"] = table[f"{part}_reference"], table[f"{part}_loss"]
    return out.assign(**{k: table[k] for k in table if k not in out and not k.startswith(("train_", "val_heatmap"))
                         and k not in ("val_base",)})


__all__ = ["adopt", "check_seed", "compare_proposals", "prediction_parity", "record_checks",
           "step_parity", "translate_history"]
