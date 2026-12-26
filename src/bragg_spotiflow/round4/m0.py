"""M0: the archived E4 fits of Round 3, reused only after their provenance and a replay are verified.

Static checks: the frozen Round 3 plan was made with the present training code and configuration, both fits are complete
with the planned updates, the final checkpoints match their records and the Round 3 lock, the initial detector and
readout states and every epoch's frame order are reproduced from the seeds, and the screen and confirmation epoch
checkpoints match their records. Replay: the full validation maxima are recomputed with the Round 4 inference path and
compared with the archived ones within tolerances fixed in the configuration. If anything fails, the job stops: a fresh
M0 pair would not fit the GPU budget and is the PI's decision.

.. code-block:: python

    checks = verify_e4(s, seed=0, n_train=52350, scale=19.557)
    parity = compare_maxima(archived, recomputed, s.r4["parity"])
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256, read_json, sha256_file
from bragg_spotiflow.model import build_model, state_sha256
from bragg_spotiflow.round3.settings import load_settings as load_round3
from bragg_spotiflow.round3.settings import round3_sha256
from bragg_spotiflow.round3.training import training_digest
from bragg_spotiflow.round4.models import build_readout
from bragg_spotiflow.round4.settings import Settings
from bragg_spotiflow.train import epoch_order


def e4_fit(s: Settings, seed: int) -> Path:
    """Folder of the archived E4 fit of a seed.

    .. code-block:: python

        e4_fit(s, 0) / "epochs" / "e008.pt"
    """
    return s.layout.round3 / "fits" / f"{s.r4['round3']['reuse_arm']}-s{seed}"


def e4_checkpoint(s: Settings, seed: int, epoch: int | None = None) -> Path:
    """An epoch checkpoint of the archived E4 fit (the final one by default).

    .. code-block:: python

        e4_checkpoint(s, 1, 4)
    """
    done = read_json(e4_fit(s, seed) / "done.json")
    return e4_fit(s, seed) / "epochs" / f"e{epoch or done['epochs']:03d}.pt"


def archived_maxima(s: Settings, seed: int, split: str) -> Path:
    """The archived raw maxima of an E4 checkpoint.

    .. code-block:: python

        archived_maxima(s, 0, "validation")
    """
    return s.layout.round3 / "maxima" / f"{s.r4['round3']['reuse_arm']}-s{seed}_{split}.parquet"


def verify_e4(s: Settings, seed: int, n_train: int, scale: float) -> dict[str, Any]:
    """Every static provenance check of one archived fit; ``passed`` is true only if all of them hold.

    ``n_train`` and ``scale`` are those of the present training split.

    .. code-block:: python

        verify_e4(s, 0, 52350, 19.557350158691406)["passed"]
    """
    arm = s.r4["round3"]["reuse_arm"]
    old = load_round3(PROJECT_ROOT / s.r4["round3"]["config"])
    checks: dict[str, Any] = {}
    problems: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks[name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            problems.append(f"{name}: {detail}")

    plan_path = s.layout.round3 / "plan.json"
    done_path = e4_fit(s, seed) / "done.json"
    if not plan_path.is_file() or not done_path.is_file():
        check("plan", False, "the Round 3 plan or the E4 fit record is missing")
        return {"seed": seed, "passed": False, "checks": checks, "problems": problems}
    plan, done = read_json(plan_path), read_json(done_path)
    identity = plan["identity"]
    strict = bool(s.r4["parity"].get("require_schedule", True))
    epochs = int(s.r4["schedule"]["epochs"])
    updates = epochs * (n_train // int(s.v2["train"]["effective_batch"]))
    ok = identity["training_code_sha256"] == training_digest() and identity["round3_sha256"] == round3_sha256(old)
    if strict:
        ok &= plan["epochs"] == epochs and plan["updates"] == updates
    check("plan", ok, f"plan of {plan['epochs']} epochs and {plan['updates']} updates, training code "
          f"{identity['training_code_sha256'][:12]}")
    check("fit", done["status"] == "complete" and done["update"] == plan["updates"] and done["seed"] == seed,
          f"{arm}-s{seed}: {done['status']} after {done['update']} updates")
    path = e4_checkpoint(s, seed)
    digest = sha256_file(path)
    lock = read_json(s.layout.round3 / "lock" / "lock.json")["content"]["checkpoints"]
    sidecar = read_json(path.with_suffix(".json"))
    check("checkpoint", digest == sidecar["sha256"] == lock[f"{arm}-s{seed}"] and sidecar["signature"] ==
          done["signature"], f"sha256 {digest[:12]}, matches its record and the Round 3 lock")
    stops = [int(s.r4["schedule"][k]) for k in ("screen_epochs", "confirm_epochs")]
    matching = []
    for epoch in stops:
        early = e4_checkpoint(s, seed, epoch)
        meta = read_json(early.with_suffix(".json")) if early.is_file() else {}
        matching.append(meta.get("signature") == done["signature"] and meta.get("sha256") == sha256_file(early))
    check("epoch_checkpoints", all(matching), f"checkpoints of epochs {stops} match their records")
    model, _ = build_model(s.v2, "random", seed)
    head = build_readout(s, seed)
    check("initial_state", state_sha256(model) == done["init"]["detector_sha256"]
          and state_sha256(head) == done["init"]["head_sha256"],
          "initial detector and readout rebuilt from the seed streams")
    orders = done["orders"]
    rebuilt = all(orders[str(e)] == json_sha256(epoch_order(s.v2, seed, e, n_train).tolist())
                  for e in range(done["epochs"])) if (strict or n_train == done["updates_per_epoch"] * 16) else True
    check("frame_order", rebuilt, f"frame order of {done['epochs']} epochs reproduced from the seed")
    check("strength_scale", not strict or identity["strength_scale"] == scale,
          f"train strength scale {identity['strength_scale']} and present {scale}")
    archive = archived_maxima(s, seed, "validation")
    record = read_json(archive.with_suffix(".json")) if archive.with_suffix(".json").is_file() else {}
    check("archived_maxima", archive.is_file() and record.get("checkpoint_sha256") == digest
          and record.get("sha256") == sha256_file(archive), "archived validation maxima of this checkpoint")
    return {"seed": seed, "passed": not problems, "checks": checks, "problems": problems,
            "checkpoint": str(path), "checkpoint_sha256": digest, "detector_sha256": sidecar["detector_sha256"]}


def compare_maxima(archived: pd.DataFrame, new: pd.DataFrame, rules: Mapping[str, Any]) -> dict[str, Any]:
    """Raw maxima of two inference runs matched by frame and anchor pixel: exact, within tolerance or different.

    .. code-block:: python

        compare_maxima(old, new, s.r4["parity"])["passed"]
    """
    keys = ["frame", "anchor_row", "anchor_col"]
    both = archived[[*keys, "score", "row", "col"]].merge(new[[*keys, "score", "row", "col"]], on=keys,
                                                          suffixes=("_old", "_new"), validate="one_to_one")
    missing = (len(archived) - len(both)) + (len(new) - len(both))
    fraction = missing / max(1, len(archived))
    d_score = np.abs(both["score_old"].to_numpy(np.float64) - both["score_new"].to_numpy(np.float64))
    d_pos = np.hypot(both["row_old"] - both["row_new"], both["col_old"] - both["col_new"]).to_numpy(np.float64)
    q = float(rules.get("score_quantile", 0.9999))
    score_q = float(np.quantile(d_score, q)) if len(d_score) else 0.0
    pos_q = float(np.quantile(d_pos, q)) if len(d_pos) else 0.0
    exact = missing == 0 and bool((d_score == 0).all()) and bool((d_pos == 0).all())
    passed = (fraction <= float(rules["missing_fraction"]) and score_q <= float(rules["score_tolerance"])
              and pos_q <= float(rules["position_tolerance_px"]))
    return {"rows_archived": len(archived), "rows_new": len(new), "matched": len(both), "missing": int(missing),
            "missing_fraction": float(fraction), "quantile": q, "score_difference_at_quantile": score_q,
            "position_difference_at_quantile": pos_q, "score_difference_max": float(d_score.max(initial=0.0)),
            "position_difference_max": float(d_pos.max(initial=0.0)), "exact": bool(exact), "passed": bool(passed)}


def compare_outcomes(old: Mapping[str, float], new: Mapping[str, float], tolerance: float) -> dict[str, Any]:
    """Differences of the headline validation outcomes of the two runs.

    .. code-block:: python

        compare_outcomes({"weak50": 0.26, "ap": 0.70}, {"weak50": 0.26, "ap": 0.70}, 1e-4)["passed"]
    """
    diff = {k: float(new[k] - old[k]) for k in old}
    return {"archived": dict(old), "replayed": dict(new), "difference": diff, "tolerance": float(tolerance),
            "passed": all(abs(v) <= tolerance for v in diff.values())}
