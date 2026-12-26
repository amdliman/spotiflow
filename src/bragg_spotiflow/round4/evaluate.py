"""The CPU job after the lock: test labels, matching, the paired family bootstrap and the decisions.

Only M0 and the challenger reach the test split. Every checkpoint is scored with the validation cutoffs of the lock;
nothing is chosen on test. Draws share one set of
family multiplicities, so all differences are paired; both FROC and AP draws are exact.

.. code-block:: python

    open_test_labels(s, workers=32)
    score_tests(s, verify_lock(s), workers=32)
    bootstrap(s, verify_lock(s), workers=32)
    analyze(s, verify_lock(s))["decision"]["decision"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.evaluation import historical_families
from bragg_spotiflow.round3.frames import load_labels, verify_cache
from bragg_spotiflow.round3.test_labels import build_test_labels
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.data import split_tables
from bragg_spotiflow.round4.froc import Ranking, alert_4mrad, contrast, decide, deployment
from bragg_spotiflow.round4.runs import maxima_path, score_path
from bragg_spotiflow.round4.settings import Settings, fit_name, receipt, require_open, write_receipt
from bragg_spotiflow.round4.steps import curve_points
from bragg_spotiflow.train import decode_pool


def statistics_folder(s: Settings) -> Path:
    """Folder of the bootstrap draws and the analysis record."""
    return s.layout.evaluation / "statistics"


def open_test_labels(s: Settings, workers: int) -> dict[str, Any]:
    """The A8 test labels: Round 3's verified cache is linked in; the frozen rule rebuilds it only if that fails.

    .. code-block:: python

        open_test_labels(s, 32)["origin"]
    """
    require_open(s, "test")
    frames = split_tables(s, "test")
    target, source = s.layout.test_labels, s.layout.round3 / "evaluation_only" / "a8_test"
    if source.is_dir() and not target.exists() and not target.is_symlink():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source, target_is_directory=True)
    problem = ""
    if target.is_symlink():
        try:
            record = verify_cache(s, "test", frames)
            return {"origin": "Round 3 test label cache, linked and verified", "source": str(source),
                    "label_sha256": record["label_sha256"], "frame_order_sha256": record["frame_order_sha256"],
                    "sha256": record["sha256"]}
        except (OSError, RuntimeError) as err:
            problem = str(err)
            target.unlink()
    record = build_test_labels(s, workers)
    return {"origin": "built with the frozen A8 rule after the lock", "reuse_problem": problem,
            "label_sha256": record["label_sha256"], "frame_order_sha256": record["frame_order_sha256"],
            "sha256": record["sha256"]}


def test_context(s: Settings) -> SC.Context:
    """All test frames with their references."""
    frames = split_tables(s, "test")
    return SC.build_context(s, "test", None, load_labels(s, "test", frames))


def event_table(ctx: SC.Context, ev: pd.DataFrame) -> pd.DataFrame:
    """Matched events with the family, angle and weak flag needed to recount every ranked result."""
    frame, status, ref = ev["frame"].to_numpy(), ev["status"].to_numpy(), ev["ref"].to_numpy()
    weak = np.where(status == SC.TP, ctx.refs["weak"].to_numpy(bool)[np.where(status == SC.TP, ref, 0)], False)
    return pd.DataFrame({"frame": frame, "site": ev["site"].to_numpy(), "logit": ev["logit"].to_numpy(np.float64),
                         "row": ev["row"].to_numpy(np.float32), "col": ev["col"].to_numpy(np.float32),
                         "status": status.astype(np.int8), "ref": ref, "weak": weak,
                         "family": ctx.frames["family"].to_numpy()[frame].astype(np.int16),
                         "alpha": ctx.frames["alpha_mrad"].to_numpy()[frame].astype(np.int8)})


def family_table(ctx: SC.Context) -> pd.DataFrame:
    """Frames, weak sites and sites per family for every scope (all angles and each angle)."""
    rows = []
    alphas = ctx.frames["alpha_mrad"].to_numpy()
    for scope in ("all", *(str(int(a)) for a in sorted(np.unique(alphas)))):
        frames, weak, refs = ctx.family_counts(None if scope == "all" else alphas == int(scope))
        rows.append(pd.DataFrame({"scope": scope, "family": np.arange(ctx.n_families), "frames": frames,
                                  "weak": weak, "refs": refs}))
    return pd.concat(rows, ignore_index=True)


def score_test(s: Settings, name: str, seed: int, lock: Mapping[str, Any], ctx: SC.Context,
               pool: Executor | None) -> None:
    """Ranked metrics and the frozen validation cutoffs of one checkpoint on test."""
    key = fit_name(name, seed)
    inference = receipt(s, f"test-{name}-s{seed}")
    if inference is None or inference["record"]["lock"] != lock["content_sha256"]:
        raise RuntimeError(f"test inference of {key} is missing or was made under another lock")
    maxima = pd.read_parquet(maxima_path(s, name, seed, "test"))
    ev = SC.match_events(s, ctx, maxima, pool=pool)
    ranked = SC.ranked_metrics(s, ctx, ev)
    budget = f"{s.r4['evaluation']['budget']:g}"
    strict = SC.ranking(ctx, SC.match_events(s, ctx, maxima, float(s.r4["evaluation"]["sensitivity_match_px"]), pool))
    ranked["sensitivity_1px"] = {"weak50": strict.point(float(budget))["y"],
                                 "ap": float(strict.ap(np.ones((1, ctx.n_families)))[0])}
    folder = score_path(s, name, seed, "test")
    folder.mkdir(parents=True, exist_ok=True)
    outputs = []
    scale = receipt(s, f"validate-{name}-s{seed}")["record"]["scale"]
    frozen = {}
    for mark, cutoff in lock["content"]["cutoffs"][key].items():
        main = mark == budget
        op = SC.operating_metrics(s, ctx, ev, maxima, float(cutoff), scale if main else None, pool)
        frozen[mark] = {"cutoff": float(cutoff), "summary": op["summary"], "angles": op["angles"]}
        if main:
            frozen[mark]["munshi"] = op["munshi"]
            atomic_parquet(op["frames"], folder / "frames.parquet")
            atomic_parquet(op["munshi_frames"], folder / "munshi_frames.parquet")
            for part in ("strata", "stages", "pairs"):
                op[part].to_csv(folder / f"{part}.csv", index=False)
            np.save(folder / "match_distance.npy", op["distance"])
            outputs += [folder / f for f in ("frames.parquet", "munshi_frames.parquet", "strata.csv", "stages.csv",
                                             "pairs.csv", "match_distance.npy")]
    atomic_parquet(event_table(ctx, ev), folder / "events.parquet")
    family_table(ctx).to_csv(folder / "families.csv", index=False)
    curve_points(SC.ranking(ctx, ev), s.r4["evaluation"]["fp_marks"]).to_csv(folder / "curve.csv", index=False)
    write_json(folder / "summary.json", ranked | {"arm": name, "seed": seed, "split": "test", "scale": scale,
                                                  "frozen": frozen, "lock": lock["content_sha256"]})
    outputs += [folder / f for f in ("events.parquet", "families.csv", "curve.csv", "summary.json")]
    write_receipt(s, f"testscore-{name}-s{seed}", "evaluation", outputs, {"lock": lock["content_sha256"]})


def score_tests(s: Settings, lock: Mapping[str, Any], workers: int) -> None:
    """Score every locked checkpoint once (finished ones are kept).

    .. code-block:: python

        score_tests(s, verify_lock(s), 32)
    """
    pending = [(name, seed) for name in lock["content"]["arms"] for seed in s.r4["seeds"]
               if (receipt(s, f"testscore-{name}-s{seed}") or {}).get("record", {}).get("lock")
               != lock["content_sha256"]]
    if not pending:
        return
    ctx = test_context(s)
    with decode_pool(workers) as pool:
        for name, seed in pending:
            print(f"scoring test {name}-s{seed}", flush=True)
            score_test(s, name, seed, lock, ctx, pool)


def _draws(job: tuple[str, str, str, float, int, int, list[int]]) -> str:
    """FROC and AP of the point estimate (row 0) and of every family draw for one checkpoint."""
    events_path, families_path, out_path, budget, draws, seed, exclude = job
    ev = pd.read_parquet(events_path, columns=["logit", "status", "weak", "family", "alpha"])
    families = pd.read_csv(families_path, dtype={"scope": str})
    n = int(families["family"].max()) + 1
    multiplicity = np.vstack([np.ones((1, n)), bootstrap_multiplicity(n, draws, seed)])
    out: dict[str, np.ndarray] = {}
    for scope, counts in families.groupby("scope", sort=False):
        keep = np.ones(len(ev), bool) if scope == "all" else ev["alpha"].to_numpy() == int(scope)
        part = ev[keep]
        ranking = Ranking.from_events(part["logit"].to_numpy(), part["status"].to_numpy(), part["weak"].to_numpy(),
                                      part["family"].to_numpy(), counts["frames"].to_numpy(),
                                      counts["weak"].to_numpy(), counts["refs"].to_numpy())
        out[f"weak_{scope}"] = ranking.froc(multiplicity, budget)["y"]
        if scope != "all":
            continue
        out["ap"] = ranking.ap(multiplicity)
        if exclude:
            # Sensitivity without the previously inspected families: their multiplicity is zero in every row.
            without = multiplicity.copy()
            without[:, exclude] = 0
            out["weak_excluded"] = ranking.froc(without, budget)["y"]
            out["ap_excluded"] = ranking.ap(without)
    tmp = Path(out_path).with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(out_path)
    return out_path


def bootstrap(s: Settings, lock: Mapping[str, Any], workers: int) -> dict[str, Any]:
    """Draws of every locked checkpoint, also without the previously inspected families.

    .. code-block:: python

        bootstrap(s, verify_lock(s), 16)["draws"]
    """
    e = s.r4["evaluation"]
    out = statistics_folder(s)
    out.mkdir(parents=True, exist_ok=True)
    historical = historical_families(s, split_tables(s, "test")).tolist()
    jobs = []
    for name in lock["content"]["arms"]:
        for seed in s.r4["seeds"]:
            folder = score_path(s, name, seed, "test")
            path = out / f"{fit_name(name, seed)}.npz"
            done = receipt(s, f"draws-{name}-s{seed}")
            if done is None or done["record"]["lock"] != lock["content_sha256"]:
                jobs.append((name, seed, (str(folder / "events.parquet"), str(folder / "families.csv"), str(path),
                                          float(e["budget"]), int(e["bootstrap"]["draws"]),
                                          int(e["bootstrap"]["seed"]), historical)))
    if jobs:
        with decode_pool(min(workers, len(jobs))) as pool:
            for (name, seed, job), _ in zip(jobs, pool.map(_draws, [j for _, _, j in jobs]), strict=True):
                write_receipt(s, f"draws-{name}-s{seed}", "evaluation", [Path(job[2])],
                              {"lock": lock["content_sha256"]})
    return {"draws": int(e["bootstrap"]["draws"]), "seed": int(e["bootstrap"]["seed"]),
            "excluded_families": historical}


def load_draws(s: Settings, name: str, seed: int) -> dict[str, np.ndarray]:
    """Saved draws of a checkpoint; row 0 is the point estimate."""
    with np.load(statistics_folder(s) / f"{fit_name(name, seed)}.npz") as z:
        return {k: z[k] for k in z.files}


def arm_values(s: Settings, name: str) -> dict[str, list[float]]:
    """Seed values of every test metric of an arm (ranked metrics and the frozen operating point at the budget).

    .. code-block:: python

        arm_values(s, "M0")["weakFrozen"]
    """
    budget = f"{s.r4['evaluation']['budget']:g}"
    rows = []
    for seed in s.r4["seeds"]:
        r = read_json(score_path(s, name, seed, "test") / "summary.json")
        point = r["froc"][budget]
        op = r["frozen"][budget]["summary"]
        weak4 = r["angles"].get("4", {}).get("froc", {}).get(budget)
        rows.append({
            "weak50": point["y"] if point["supported"] else float("nan"),
            "weak4": weak4["y"] if weak4 and weak4["supported"] else float("nan"),
            "ap": r["ap"], "irap": r["irap"], "pair": op["pair"], "fp": op["fp_per_frame"],
            "weakFrozen": op["weak_recall"], "precision": op["precision"], "recall": op["recall"], "mae": op["mae_px"]})
    return {k: [float(row[k]) for row in rows] for k in rows[0]}


def _paired(s: Settings, first: str, second: str, values: Mapping[str, Mapping[str, list[float]]],
            keys: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """``first - second`` with intervals; ``keys`` pairs a value name with its draw array."""
    points, draws = [], []
    for name in (first, second):
        saved = [load_draws(s, name, seed) for seed in s.r4["seeds"]]
        for value, array in keys:
            stored = np.array([d[array][0] for d in saved])
            if not np.allclose(stored, values[name][value], atol=1e-9, equal_nan=True):
                raise AssertionError(f"{name} {value}: bootstrap point {stored} differs from the scored value")
        points.append({value: values[name][value] for value, _ in keys})
        draws.append({value: np.stack([d[array][1:] for d in saved]) for value, array in keys})
    return contrast(points[0], points[1], draws[0], draws[1])


def contrasts(s: Settings, lock: Mapping[str, Any], values: Mapping[str, Mapping[str, list[float]]]
              ) -> dict[str, dict[str, Any]]:
    """The paired contrast of the challenger against M0 (the only pair with test results).

    .. code-block:: python

        contrasts(s, lock, values)["C-M0"]["weak50"]["delta"]
    """
    challenger = lock["content"]["selected"]["challenger"]
    keys = ("weak50", "weak_all"), ("ap", "ap"), ("weak4", "weak_4")
    return {"C-M0": _paired(s, challenger, "M0", values, keys) | {"arms": [challenger, "M0"]}}


def common_sites(s: Settings, ctx: SC.Context, challenger: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Matched common sites and recovered or lost weak sites per frame (challenger against M0 at frozen cutoffs)."""
    weak = ctx.refs["weak"].to_numpy(bool)
    frame = ctx.refs["frame"].to_numpy()
    tables, rows = [], []
    for seed in s.r4["seeds"]:
        a = np.load(score_path(s, challenger, seed, "test") / "match_distance.npy")
        b = np.load(score_path(s, "M0", seed, "test") / "match_distance.npy")
        found_a, found_b = np.isfinite(a), np.isfinite(b)
        common = found_a & found_b
        recovered, lost = weak & found_a & ~found_b, weak & found_b & ~found_a
        rows.append({"seed": seed, "common_sites": int(common.sum()), "common_weak_sites": int((common & weak).sum()),
                     "mae_common_challenger_px": float(a[common].mean()) if common.any() else float("nan"),
                     "mae_common_M0_px": float(b[common].mean()) if common.any() else float("nan"),
                     "weak_recovered": int(recovered.sum()), "weak_lost": int(lost.sum()),
                     "weak_sites": int(weak.sum())})
        counts = {k: np.bincount(frame[v], minlength=len(ctx.frames)) for k, v in (
            ("common", common), ("weak_recovered", recovered), ("weak_lost", lost))}
        tables.append(ctx.frames[["frame_id", "alpha_mrad", "family"]].assign(seed=seed, **counts))
    return pd.concat(tables, ignore_index=True), rows


def prefix_invariance(s: Settings, ctx: SC.Context, name: str, seed: int, cutoff: float, pool: Executor | None) -> bool:
    """Matching only the detections above a cutoff gives the outcomes of the full ranked list above it."""
    maxima = pd.read_parquet(maxima_path(s, name, seed, "test"))
    full = SC.match_events(s, ctx, maxima, pool=pool)
    part = SC.match_events(s, ctx, maxima[maxima["score"] >= cutoff], pool=pool)
    keys = ["frame", "site", "status", "ref"]
    return full[full["logit"] >= cutoff][keys].reset_index(drop=True).equals(part[keys].reset_index(drop=True))


def excluding_inspected(s: Settings, challenger: str) -> dict[str, Any] | None:
    """The primary contrast without the previously inspected families (``None`` if no such family is in test)."""
    keys = (("weak50", "weak_excluded"), ("ap", "ap_excluded"))
    points, draws = [], []
    for name in (challenger, "M0"):
        saved = [load_draws(s, name, seed) for seed in s.r4["seeds"]]
        if keys[0][1] not in saved[0]:
            return None
        points.append({metric: [float(d[array][0]) for d in saved] for metric, array in keys})
        draws.append({metric: np.stack([d[array][1:] for d in saved]) for metric, array in keys})
    return contrast(points[0], points[1], draws[0], draws[1])


def analyze(s: Settings, lock: Mapping[str, Any], workers: int = 1) -> dict[str, Any]:
    """Arm values, contrasts, the mechanical decision, the 4 mrad alert, both deployment checks and sensitivities.

    .. code-block:: python

        analyze(s, verify_lock(s))["recommendation"]
    """
    e, rules = s.r4["evaluation"], s.r4["decision"]
    selected = lock["content"]["selected"]
    challenger = selected["challenger"]
    arms = list(lock["content"]["arms"])
    values = {name: arm_values(s, name) for name in arms}
    table = contrasts(s, lock, values)
    primary = table["C-M0"]
    failures = []
    for seed in s.r4["seeds"]:
        teacher = s.layout.cache / "teacher" / f"s{seed}.json"
        if s.r4["stage2"].get(challenger, {}).get("consistency") and read_json(teacher)["targets"] == 0:
            failures.append(f"empty consistency targets in seed {seed}")
    decision = decide(primary["weak50"], primary["ap"], rules, float(e["min_valid_fraction"]), failures)
    four = primary["weak4"]
    alert = {"raised": alert_4mrad(four, rules), "delta": four["delta"], "low": four["low"], "high": four["high"],
             "defined": bool(np.isfinite([four["delta"], four["high"]]).all())}
    checks = deployment(values[challenger], values["M0"], rules)
    recommended = (decision["decision"] == "Ranking gain supported" and alert["defined"] and not alert["raised"]
                   and checks["transfer"] and checks["frozen_improvement"])
    excluded = excluding_inspected(s, challenger)
    saved_challenger, saved_reference = [[load_draws(s, name, seed) for seed in s.r4["seeds"]]
                                         for name in (challenger, "M0")]
    ctx = test_context(s)
    sites, sites_rows = common_sites(s, ctx, challenger)
    atomic_parquet(sites, statistics_folder(s) / "common_sites.parquet")
    cutoff = float(lock["content"]["cutoffs"][fit_name(challenger, 0)][f"{e['budget']:g}"])
    with decode_pool(workers) as pool:
        invariant = prefix_invariance(s, ctx, challenger, s.r4["seeds"][0], cutoff, pool)
    if not invariant:
        decision = {"decision": "Unavailable", "reason": "matching is not invariant to the score prefix"}
        recommended = False
    paired = {a: np.mean([d[a][1:] for d in saved_challenger], axis=0) - np.mean([d[a][1:] for d in saved_reference],
                                                                              axis=0) for a in ("weak_all", "ap")}
    joint = int((np.isfinite(paired["weak_all"]) & np.isfinite(paired["ap"])).sum())
    record = {"lock": lock["content_sha256"], "arms": arms, "parent": selected["parent"], "challenger": challenger,
              "joint_valid_draws": joint,
              "values": values, "contrasts": table, "decision": decision, "alert_4mrad": alert, "deployment": checks,
              "recommendation": bool(recommended), "excluding_inspected_families": excluded,
              "common_sites": sites_rows, "prefix_invariance": bool(invariant)}
    write_json(statistics_folder(s) / "analysis.json", record)
    write_receipt(s, "analysis", "evaluation", [statistics_folder(s) / "analysis.json",
                                                statistics_folder(s) / "common_sites.parquet"],
                  {"lock": lock["content_sha256"]})
    return record
