"""Validation scoring, selection, the shared lock, test scoring, paired family bootstrap and the verdict.

A *pipeline* is a system with one decoder setting: ``E5-s1@nms2`` or ``FCUNet-contrast@nms3``. Every pipeline goes
through the same functions. Validation chooses the pipelines and all thresholds; the lock freezes them; the test split
is scored once with them.

Bootstrap: whole crystal families are resampled, with the same 2,000 draws for every pipeline, so differences are
paired. Thresholds and selections stay fixed. Count AP and IR-AP of a draw come from per-family counts in 20,000 score
bins that never split equal scores; the exact point value must agree with the binned one to 5e-4.

.. code-block:: python

    validate(s, ["E4-s0", ...], pool)
    lock = write_lock(s)
    score_locked(s, "test", pool)
    compare(s, "test")["verdict"]
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.data import read_catalog
from bragg_spotiflow.round2.munshi import munshi_frame
from bragg_spotiflow.round2.network import strength_from_u
from bragg_spotiflow.round2.scoring import metrics_for_multiplicity
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3 import scoring as SC
from bragg_spotiflow.round3.diagnosis import loss_stages, stage_table
from bragg_spotiflow.round3.frames import Labels, load_labels, load_manifest, split_frames
from bragg_spotiflow.round3.maxima import select
from bragg_spotiflow.round3.settings import ARMS, Settings, package_digest, require_open, round3_sha256, utc

BINS, BIN_TOLERANCE = 20_000, 5e-4
MIN_FAMILIES = 10              # strata with fewer families get no interval
MODULES = ("round3/maxima.py", "round3/scoring.py", "round3/evaluation.py", "round3/diagnosis.py", "a8/scoring.py",
           "matching.py", "metrics.py", "round2/munshi.py", "round2/scoring.py")


# ---------------------------------------------------------------------------------------------------------------------
# Pipelines and split tables
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pipeline:
    """One system with its ranking score and NMS radius.

    .. code-block:: python

        Pipeline("FCUNet", "contrast", 2.0).name      # 'FCUNet-contrast@nms2'
    """

    system: str
    score: str
    nms: float

    @property
    def name(self) -> str:
        return f"{self.system}{'-' + self.score if self.system == 'FCUNet' else ''}@nms{self.nms:g}"


def spotiflow_systems(s: Settings) -> list[str]:
    """Names of the six fits in fixed order.

    .. code-block:: python

        spotiflow_systems(s)   # ['E4-s0', 'E4-s1', 'E5-s0', ...]
    """
    return [f"{a}-s{seed}" for a in ARMS for seed in s.r3["seeds"]]


def pipelines(s: Settings, systems: Iterable[str]) -> list[Pipeline]:
    """Every decoder setting of the given systems, in the fixed configuration order.

    .. code-block:: python

        pipelines(s, ["FCUNet"])     # three scores at two NMS radii
    """
    return [Pipeline(system, score, float(nms)) for system in systems
            for score in (s.r3["fcunet"]["scores"] if system == "FCUNet" else ["score"])
            for nms in s.r3["decode"]["nms_px"]]


@dataclass
class SplitTables:
    """Labels and derived reference tables of a split, shared by all pipelines."""

    labels: Labels
    frames: pd.DataFrame
    refs: pd.DataFrame
    pairs: pd.DataFrame
    n_families: int
    eligible: np.ndarray


def load_tables(s: Settings, split: str) -> SplitTables:
    """References with ranks and attributes, close pairs, and frames with crystal system and element count.

    .. code-block:: python

        t = load_tables(s, "validation")
        t.frames[["alpha_mrad", "system", "n_elements"]]
    """
    e, we = s.r3["evaluation"], s.v2["evaluation"]
    frames = split_frames(load_manifest(s), split)
    composition = read_catalog(s.v2).drop_duplicates("uuid").set_index("uuid")["composition"]
    frames["n_elements"] = frames["uuid"].map(composition).str.count(";").to_numpy() + 1
    labels = load_labels(s, split, frames)
    refs = SC.reference_attributes(labels.references, frames, we["weak_percentile"], we["strong_percentile"])
    pairs = SC.close_pairs(refs, len(frames), e["pair_max_px"], e["pair_edges_px"])
    n = int(frames["family"].max()) + 1
    return SplitTables(labels, frames, refs, pairs, n, MT.family_eligible(refs, n).astype(np.float64))


def load_maxima(s: Settings, system: str, split: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verified raw maxima of one system on one split.

    .. code-block:: python

        maxima, record = load_maxima(s, "E4-s0", "validation")
    """
    require_open(s, split)
    path = s.layout.maxima / f"{system}_{split}.parquet"
    record = read_json(path.with_suffix(".json"))
    if sha256_file(path) != record["sha256"]:
        raise RuntimeError(f"{path.name} changed after it was written")
    return pd.read_parquet(path), record


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------


def operating_totals(table: pd.DataFrame, n_families: int, eligible: np.ndarray) -> dict[str, float]:
    """All operating metrics of a per-frame table, summed over the split.

    .. code-block:: python

        operating_totals(frame_table, F, eligible)["fp_per_frame"]
    """
    return {k: float(v[0]) for k, v in operating_draws(table, n_families, np.ones((1, n_families)), eligible).items()}


def operating_draws(table: pd.DataFrame, n_families: int, m: np.ndarray, eligible: np.ndarray) -> dict[str, np.ndarray]:
    """Operating metrics per row of family multiplicities (Round 2's function plus the Round 3 counts).

    .. code-block:: python

        operating_draws(frame_table, F, multiplicity, eligible)["pair_recall"]
    """
    out = metrics_for_multiplicity(table, n_families, m, eligible)
    fam = table["family"].to_numpy(np.int64)
    sums = {c: m @ np.bincount(fam, weights=table[c].to_numpy(np.float64), minlength=n_families) for c in (
        "detections", "ignored", "ignored_score_3_to_5", "ignored_shoulder", "duplicate", "near_duplicate", "pair_n",
        "pair_both") if c in table}

    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)

    for name in ("detections", "ignored", "ignored_score_3_to_5", "ignored_shoulder", "duplicate"):
        out[f"{name}_per_frame"] = ratio(sums[name], out["n_frames"])
    out["matched_fraction_before_exclusions"] = ratio(out["tp"], sums["detections"])
    out["duplicate_rate"] = ratio(sums["duplicate"], sums["detections"])
    out["near_duplicate_rate"] = ratio(sums["near_duplicate"], sums["detections"])
    if "pair_n" in sums:
        out["pair_recall"], out["pair_n"] = ratio(sums["pair_both"], sums["pair_n"]), sums["pair_n"]
    return out


def validate_pipeline(s: Settings, p: Pipeline, t: SplitTables, maxima: pd.DataFrame, record: Mapping[str, Any],
                      pool: Executor | None) -> dict[str, Any]:
    """Score one pipeline on validation: ranked metrics, thresholds of every FP budget, 1 px sensitivity, curve.

    .. code-block:: python

        validate_pipeline(s, Pipeline("E4-s0", "score", 2.0), t, maxima, record, pool)["marks"]["50"]
    """
    out = s.layout.root / "evaluation" / "validation" / f"{p.name}.json"
    identity = {"maxima_sha256": record["sha256"], "code_sha256": package_digest(*MODULES),
                "round3_sha256": round3_sha256(s)}
    if out.is_file() and (old := read_json(out))["identity"] == identity:
        return old
    e, n = s.r3["evaluation"], len(t.frames)
    family = t.frames["family"].to_numpy()
    cand = SC.ranked(select(maxima, p.nms), p.score)
    result: dict[str, Any] = {"pipeline": p.name, "system": p.system, "score": p.score, "nms_px": p.nms,
                              "identity": identity, "utc": utc()}
    primary = f"{e['primary_mark']:g}"
    for radius in (e["match_radius_px"], e["sensitivity_match_px"]):
        ev = SC.match_split(cand, t.refs, t.labels.unresolved, n, radius, e["ignore_radius_px"], pool,
                            e["near_duplicate_px"])
        table = SC.cutoff_table(ev, t.refs, family, t.n_families)
        point = SC.summarize(ev, t.refs, t.frames, e["fp_marks"], table)
        if radius == e["match_radius_px"]:
            result |= point
            cutoff = point["marks"][primary]["threshold"]
            out.parent.mkdir(parents=True, exist_ok=True)
            SC.recall_curve(table).to_csv(out.with_suffix(".csv"), index=False, float_format="%.7g")
        operating = operating_totals(SC.frame_table(ev, t.refs, t.labels.unresolved, t.frames, cutoff, t.pairs,
                                                    e["match_radius_px"]), t.n_families, t.eligible)
        # The 1 px repetition keeps the deployed 2 px threshold.
        result["operating" if radius == e["match_radius_px"] else "operating_1px"] = operating | (
            {} if radius == e["match_radius_px"] else {"ap": point["ap"], "irap": point["irap"]})
    write_json(out, result)
    return result


def validate(s: Settings, systems: Sequence[str], pool: Executor | None) -> list[dict[str, Any]]:
    """Every decoder setting of the given systems on validation; finished pipelines are kept.

    .. code-block:: python

        validate(s, spotiflow_systems(s), pool)
    """
    t = load_tables(s, "validation")
    rows = []
    for system in systems:
        maxima, record = load_maxima(s, system, "validation")
        rows += [validate_pipeline(s, p, t, maxima, record, pool) for p in pipelines(s, [system])]
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Selection and lock
# ---------------------------------------------------------------------------------------------------------------------


def choose(table: pd.DataFrame, margin: float) -> pd.DataFrame:
    """Rank settings: eligible within ``margin`` of the best count AP, then weak recall, count AP, IR-AP, order.

    ``table`` holds one row per setting in the fixed configuration order with ``ap``, ``irap`` and ``weak_recall``
    (seed means for Spotiflow). The first row of the result is the choice.

    .. code-block:: python

        choose(settings, 0.01).iloc[0]
    """
    t = table.reset_index(drop=True).copy()
    t["order"] = np.arange(len(t))
    t["eligible"] = t["ap"] >= t["ap"].max() - margin
    return t.sort_values(["eligible", "weak_recall", "ap", "irap", "order"],
                         ascending=[False, False, False, False, True], kind="stable").reset_index(drop=True)


def selection_tables(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ranked validation settings of Spotiflow (seed means) and of FCU-Net.

    .. code-block:: python

        spotiflow, fcunet = selection_tables(s)
    """
    folder, mark = s.layout.root / "evaluation" / "validation", f"{s.r3['evaluation']['primary_mark']:g}"

    def row(p: Pipeline) -> dict[str, float]:
        r = read_json(folder / f"{p.name}.json")
        return {"ap": r["ap"], "irap": r["irap"], "weak_recall": r["marks"][mark]["weak_recall"]}

    margin, rows = float(s.r3["evaluation"]["ap_margin"]), []
    for arm, nms in itertools.product(ARMS, s.r3["decode"]["nms_px"]):
        seeds = {seed: row(Pipeline(f"{arm}-s{seed}", "score", float(nms))) for seed in s.r3["seeds"]}
        rows.append({"arm": arm, "nms_px": float(nms), **pd.DataFrame(seeds.values()).mean().to_dict(),
                     **{f"weak_recall_s{k}": v["weak_recall"] for k, v in seeds.items()},
                     **{f"ap_s{k}": v["ap"] for k, v in seeds.items()}})
    fcunet = pd.DataFrame([{"score": p.score, "nms_px": p.nms, **row(p)} for p in pipelines(s, ["FCUNet"])])
    return choose(pd.DataFrame(rows), margin), choose(fcunet, margin)


def _frozen_pipeline(s: Settings, p: Pipeline) -> dict[str, Any]:
    r = read_json(s.layout.root / "evaluation" / "validation" / f"{p.name}.json")
    return {"system": p.system, "score": p.score, "nms_px": p.nms,
            "thresholds": {k: v["threshold"] for k, v in r["marks"].items()},
            "validation_record_sha256": sha256_file(s.layout.root / "evaluation" / "validation" / f"{p.name}.json")}


def write_lock(s: Settings) -> dict[str, Any]:
    """Freeze both systems and every analysis choice in one record; an existing lock is verified and returned.

    Raises
    ------
    RuntimeError
        If a system is not ready, or if an existing lock no longer matches the current state.

    .. code-block:: python

        write_lock(s)["content"]["selected"]
    """
    from bragg_spotiflow.round3 import fcunet
    from bragg_spotiflow.round3.plan import check_pairing, final_checkpoint

    if s.layout.lock_path.is_file():
        return verify_lock(s)
    fcunet_route = fcunet.route(s)
    plan = read_json(s.layout.plan_path)
    pairing = {str(seed): check_pairing(s, seed, plan["epochs"]) for seed in s.r3["seeds"]}
    spotiflow, fcu = selection_tables(s)
    arm, nms = spotiflow.iloc[0]["arm"], float(spotiflow.iloc[0]["nms_px"])
    control = float(s.r3["decode"]["controlled_nms_px"])
    chosen = [Pipeline(f"{arm}-s{seed}", "score", nms) for seed in s.r3["seeds"]]
    comparator = Pipeline("FCUNet", fcu.iloc[0]["score"], float(fcu.iloc[0]["nms_px"]))
    controlled = [Pipeline(x, "score", control) for x in spotiflow_systems(s)]
    content = {
        "round3_sha256": round3_sha256(s), "evaluation_code_sha256": package_digest(*MODULES),
        "split": read_json(s.layout.split_record), "plan_sha256": sha256_file(s.layout.plan_path),
        "selected": {"spotiflow": [p.name for p in chosen], "arm": arm, "nms_px": nms, "fcunet": comparator.name},
        "controlled": [p.name for p in controlled],
        "pipelines": {p.name: _frozen_pipeline(s, p) for p in {q.name: q for q in (
            *controlled, *chosen, comparator)}.values()},
        "checkpoints": {x: final_checkpoint(s, *_arm_seed(x))[1]["sha256"] for x in spotiflow_systems(s)},
        "pairing": pairing,
        "preprocessing": {"spotiflow": s.v2["inputs"], "fcunet": "released input layer, raw planes"},
        "strength_scale": read_json(s.layout.root / "strength_scale.json")["scale"],
        "label_rule": {"label_sha256": s.r3["a8"]["label_sha256"], "test_labels": "made after this lock"},
        "fcunet": {"route": fcunet_route, "acceptance_sha256": sha256_file(s.layout.fcunet / "acceptance.json"),
                   "archive_sha256": s.r3["fcunet"]["zip_sha256"], "passes": s.r3["fcunet"]["passes"]},
        "analysis": s.r3["evaluation"],
        "timing_policy": "round3.fcunet.benchmark_timing: raw planes in memory to final peak list, one process, batch "
                         "1 and all timing frames, first call discarded, median of the others",
        "software": {n: version(n) for n in ("torch", "numpy", "scipy", "pandas", "py4DSTEM", "spotiflow")}}
    lock = {"content": content, "content_sha256": json_sha256(content), "created_utc": utc(),
            "code": code_revision(s.layout.project), "selection_spotiflow": spotiflow.to_dict("records"),
            "selection_fcunet": fcu.to_dict("records")}
    s.layout.lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Written completely under another name, then linked: a lock appears whole or not at all, and is never replaced.
    tmp = s.layout.lock_path.with_suffix(".tmp")
    write_json(tmp, lock)
    try:
        os.link(tmp, s.layout.lock_path)
    finally:
        tmp.unlink()
    return lock


def _arm_seed(system: str) -> tuple[str, int]:
    arm, seed = system.split("-s")
    return arm, int(seed)


def verify_lock(s: Settings) -> dict[str, Any]:
    """The lock after checking that configuration, evaluation code and FCU-Net acceptance are still the frozen ones.

    .. code-block:: python

        verify_lock(s)["content"]["selected"]["arm"]
    """
    require_open(s, "test")
    lock = read_json(s.layout.lock_path)
    c = lock["content"]
    problems = [name for name, same in (
        ("lock content", json_sha256(c) == lock["content_sha256"]), ("configuration", c["round3_sha256"] ==
                                                                     round3_sha256(s)),
        ("evaluation code", c["evaluation_code_sha256"] == package_digest(*MODULES)),
        ("training plan", c["plan_sha256"] == sha256_file(s.layout.plan_path)),
        ("FCU-Net acceptance", c["fcunet"]["acceptance_sha256"] == sha256_file(
            s.layout.fcunet / "acceptance.json"))) if not same]
    if problems:
        raise RuntimeError(f"changed after the lock: {problems}")
    return lock


# ---------------------------------------------------------------------------------------------------------------------
# Bootstrap of ranked metrics
# ---------------------------------------------------------------------------------------------------------------------


def multiplicities(n_families: int, draws: int, seed: int, keep: np.ndarray | None = None) -> np.ndarray:
    """Row 0: every kept family once (the point estimate); then whole-family resamples among the kept families.

    .. code-block:: python

        multiplicities(161, 2000, 0).shape   # (2001, 161)
    """
    keep = np.arange(n_families) if keep is None else np.asarray(keep)
    out = np.zeros((draws + 1, n_families))
    out[0, keep] = 1.0
    out[1:, keep] = MT.bootstrap_multiplicity(len(keep), draws, seed)
    return out


def ranked_draws(ev: pd.DataFrame, refs: pd.DataFrame, n_families: int, m: np.ndarray, bins: int = BINS
                 ) -> dict[str, np.ndarray]:
    """Count AP and IR-AP for each multiplicity row from per-family counts in score bins.

    ``ev`` holds counted events (:func:`bragg_spotiflow.round3.scoring.counted`). Bins hold about equal numbers of TP
    and end at score levels, so equal scores stay together.

    .. code-block:: python

        ranked_draws(counted(ev, family), refs, F, multiplicities(F, 2000, 0))["ap"][1:]
    """
    s, tp = ev["logit"].to_numpy(np.float64), ev["tp"].to_numpy(bool)
    order = np.argsort(-s, kind="stable")
    s, tp, fam = s[order], tp[order], ev["family"].to_numpy(np.int64)[order]
    ref = ev["ref"].to_numpy(np.int64)[order]
    gain = np.where(tp, refs["weight"].to_numpy(np.float64)[np.where(tp, ref, 0)], 0.0)
    where = np.flatnonzero(tp)
    total = {"ap": np.bincount(refs["family"].to_numpy(), minlength=n_families).astype(np.float64),
             "irap": MT.family_eligible(refs, n_families).astype(np.float64)}
    if not len(where):
        return {k: np.where(m @ v > 0, 0.0, np.nan) for k, v in total.items()}
    # Scores at which bins end, from the highest down; events below the last TP cannot change either metric.
    cuts = np.unique(s[where[np.unique(np.linspace(0, len(where) - 1, bins).astype(np.int64))]])[::-1]
    index = np.searchsorted(-cuts, -s, side="left")
    inside = index < len(cuts)
    cell, shape = index[inside] * n_families + fam[inside], (len(cuts), n_families)

    def cumulative(weights: np.ndarray | None) -> np.ndarray:
        table = np.bincount(cell, weights=None if weights is None else weights[inside], minlength=shape[0] * shape[1])
        return np.cumsum(table.reshape(shape) @ m.T, axis=0)

    seen, hits = cumulative(None), cumulative(tp.astype(np.float64))
    precision = np.divide(hits, seen, out=np.zeros_like(seen), where=seen > 0)
    out = {}
    for name, c in (("ap", hits), ("irap", cumulative(gain))):
        den = m @ total[name]
        value = (np.diff(c, axis=0, prepend=0.0) * precision).sum(axis=0)
        out[name] = np.divide(value, den, out=np.full(len(m), np.nan), where=den > 0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Locked scoring
# ---------------------------------------------------------------------------------------------------------------------


def _munshi_chunk(jobs: list[tuple[np.ndarray, ...]], radius: float) -> list[dict[str, Any]]:
    keep = ("tp_int", "fp_int", "fn_int", "accuracy", "accuracy_missing_zero", "cause")
    return [{f"munshi_{k}": v for k, v in munshi_frame(*job, radius).items() if k in keep} for job in jobs]


def native_strength(s: Settings, system: str, cand: pd.DataFrame) -> np.ndarray:
    """Predicted linear strength of each detection in the system's own units (never negative).

    Spotiflow: readout ``u`` converted with the training scale. FCU-Net: the native map amplitude at the refined
    position; negative interpolated values are set to 0 and counted by the caller.

    .. code-block:: python

        native_strength(s, "FCUNet", detections)
    """
    if system == "FCUNet":
        return np.maximum(cand["amplitude"].to_numpy(np.float64), 0.0)
    scale = float(read_json(s.layout.root / "strength_scale.json")["scale"])
    return strength_from_u(np.maximum(cand["u_hat"].to_numpy(np.float64), 0.0), scale,
                           float(s.r3["strength"]["power"]))


def strata_sums(s: Settings, t: SplitTables, ev: pd.DataFrame, table: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Additive counts per family for every analysis group, for all angles together and for each angle.

    Reference groups: radius, strength quarter, z, neighbor separation and close-pair separation (there ``n`` are
    pairs and ``found`` are pairs with both members). Frame groups: angle, thickness, crystal system, element count;
    they also carry frames and FP. Radius groups carry the FP of their band.

    .. code-block:: python

        strata_sums(s, t, ev, table, cutoff).query("group == 'radius_px' and alpha == 4")
    """
    e, refs, frames = s.r3["evaluation"], t.refs, t.frames
    distance = SC.matched_references(ev, len(refs), cutoff)
    found, alpha = np.isfinite(distance), refs["alpha_mrad"].to_numpy()

    def band(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
        names = [f"{a:g}-{b:g}" for a, b in itertools.pairwise(edges)] + [f">={edges[-1]:g}"]
        index = np.searchsorted(np.asarray(edges, np.float64), values, side="right") - 1
        return np.asarray(names, dtype=object)[np.clip(index, 0, len(names) - 1)]

    quarter = np.minimum((refs["percentile"].to_numpy() * 4).astype(np.int64), 3)
    quarter[refs["percentile"].to_numpy() == 0.75] = 2
    base = pd.DataFrame({"family": refs["family"].to_numpy(), "alpha": alpha, "n": 1, "found": found,
                         "weak_n": refs["weak"].to_numpy(), "weak_found": found & refs["weak"].to_numpy(),
                         "frames": 0, "fp": 0})
    groups = {"radius_px": band(refs["radius_px"].to_numpy(), e["radial_edges_px"]),
              "strength_quarter": np.asarray(["1 strongest", "2", "3", "4 weakest"], dtype=object)[quarter],
              "z": band(refs["z"].to_numpy(), e["z_edges"]),
              "separation_px": band(refs["separation_px"].to_numpy(), e["separation_edges_px"])}
    parts = [base.assign(group=k, level=v) for k, v in groups.items()]
    wrong = ev[(ev["status"] == SC.FP) & (ev["logit"] >= cutoff)]
    where = wrong["frame"].to_numpy()
    radius = np.hypot(wrong["row"] - SC.a7.CENTER[0], wrong["col"] - SC.a7.CENTER[1]).to_numpy()
    empty = {"n": 0, "found": False, "weak_n": False, "weak_found": False, "frames": 0}
    parts.append(pd.DataFrame({"family": frames["family"].to_numpy()[where], "alpha":
                               frames["alpha_mrad"].to_numpy()[where], "fp": 1, "group": "radius_px",
                               "level": band(radius, e["radial_edges_px"])}).assign(**empty))
    # Every radius band is seen in every frame, so its FP rate is per frame of the angle.
    parts += [pd.DataFrame({"family": frames["family"].to_numpy(), "alpha": frames["alpha_mrad"].to_numpy(), "fp": 0,
                            "group": "radius_px", "level": level}).assign(**empty | {"frames": 1})
              for level in np.unique(groups["radius_px"])]
    both = SC.pair_outcomes(t.pairs, distance, e["match_radius_px"])["both"].to_numpy()
    first, edges = t.pairs["a"].to_numpy(), e["pair_edges_px"]
    names = np.asarray([f"{a:g}-{b:g}" for a, b in itertools.pairwise(edges)], dtype=object)
    parts.append(pd.DataFrame({"family": refs["family"].to_numpy()[first], "alpha": alpha[first], "n": 1,
                               "found": both, "weak_n": False, "weak_found": False, "frames": 0, "fp": 0,
                               "group": "pair_separation_px", "level": names[t.pairs["bin"].to_numpy()]}))
    counts = pd.DataFrame({"family": table["family"], "alpha": table["alpha_mrad"], "n": table["n_ref"],
                           "found": table["tp"], "weak_n": table["weak_n"], "weak_found": table["weak_tp"], "frames": 1,
                           "fp": table["fp"]})
    for k in ("alpha_mrad", "thickness_A", "system", "n_elements"):
        parts.append(counts.assign(group=k, level=frames[k].astype(str).to_numpy()))
    keys, values = ["group", "level", "alpha", "family"], ["n", "found", "weak_n", "weak_found", "frames", "fp"]
    summed = pd.concat([p[keys + values].astype(dict.fromkeys(values, np.float64)).groupby(keys, as_index=False).sum()
                        for p in parts], ignore_index=True).groupby(keys, as_index=False).sum()
    everything = summed.assign(alpha=0).groupby(keys, as_index=False).sum()       # alpha 0 = all angles
    return pd.concat([everything, summed], ignore_index=True)


def score_pipeline(s: Settings, split: str, name: str, t: SplitTables, maxima: pd.DataFrame, record: Mapping[str, Any],
                   lock: Mapping[str, Any], pool: Executor | None) -> dict[str, Any]:
    """Every table of one locked pipeline on one split, at its frozen thresholds; finished pipelines are kept.

    Written to ``evaluation/<split>/<pipeline>/``: ``summary.json``, ``frames.parquet``, ``strata.parquet``,
    ``stages.csv``, ``curve.csv``, ``found.npy`` (distance of every reference, NaN if missed), ``detections.parquet``
    (events at the primary threshold) and ``draws.npz``.

    .. code-block:: python

        score_pipeline(s, "test", "E4-s0@nms2", t, maxima, record, lock, pool)
    """
    out, frozen = s.layout.root / "evaluation" / split / name, lock["content"]["pipelines"][name]
    identity = {"maxima_sha256": record["sha256"], "lock": lock["content_sha256"]}
    if (out / "summary.json").is_file() and (old := read_json(out / "summary.json"))["identity"] == identity:
        return old
    out.mkdir(parents=True, exist_ok=True)
    e, n, family = s.r3["evaluation"], len(t.frames), t.frames["family"].to_numpy()
    primary, nms = f"{e['primary_mark']:g}", float(frozen["nms_px"])
    cutoff = float(frozen["thresholds"][primary])
    kept = select(maxima, nms)
    cand = SC.ranked(kept, frozen["score"])
    m = multiplicities(t.n_families, int(e["bootstrap"]["draws"]), int(e["bootstrap"]["seed"]))
    draws: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {"pipeline": name, "split": split, "identity": identity, "utc": utc(), "frames": n,
                               "families": t.n_families, "references": len(t.refs), "nms_px": nms,
                               "score": frozen["score"], "threshold": cutoff,
                               "frames_without_candidates": n - int(cand["frame"].nunique()),
                               "frames_without_references": int((np.bincount(t.refs["frame"], minlength=n) == 0).sum())}
    for radius, suffix in ((e["match_radius_px"], ""), (e["sensitivity_match_px"], "_1px")):
        ev = SC.match_split(cand, t.refs, t.labels.unresolved, n, radius, e["ignore_radius_px"], pool,
                            e["near_duplicate_px"])
        table = SC.frame_table(ev, t.refs, t.labels.unresolved, t.frames, cutoff, t.pairs, e["match_radius_px"])
        counted = SC.counted(ev, family)
        if not suffix:
            # Strength-weighted accuracy uses its own distance-order matching at 2.5 px on the same detections.
            sel = cand[cand["logit"].to_numpy() >= cutoff]
            strength, rc = native_strength(s, frozen["system"], sel), sel[["row", "col"]].to_numpy(np.float64)
            pb, rb = (SC.frame_bounds(x["frame"].to_numpy(), n) for x in (sel, t.refs))
            ref_rc, ref_g = t.refs[["row", "col"]].to_numpy(np.float64), t.refs["I_G"].to_numpy(np.float64)
            jobs = [(rc[a:b], strength[a:b], ref_rc[c:d], ref_g[c:d]) for (a, b), (c, d) in zip(pb, rb, strict=True)]
            chunks = [jobs[k:k + 100] for k in range(0, n, 100)]
            radii = [float(e["munshi_radius_px"])] * len(chunks)
            rows = [x for c in (pool.map(_munshi_chunk, chunks, radii) if pool else map(_munshi_chunk, chunks, radii))
                    for x in c]
            table = pd.concat([table, pd.DataFrame(rows)], axis=1)
            if frozen["system"] == "FCUNet":
                summary["negative_amplitudes_set_to_zero"] = int((sel["amplitude"] < 0).sum())
            atomic_parquet(table, out / "frames.parquet")
            atomic_parquet(strata_sums(s, t, ev, table, cutoff), out / "strata.parquet")
            found = SC.matched_references(ev, len(t.refs), cutoff)
            np.save(out / "found.npy", found.astype(np.float32))
            hit = ev["logit"].to_numpy() >= cutoff
            atomic_parquet(ev[hit].assign(strength=strength).astype({"dist": np.float32}), out / "detections.parquet")
            stage = loss_stages(maxima, ev, t.refs, n, nms, cutoff, frozen["score"], e["match_radius_px"], pool)
            weak = t.refs["weak"].to_numpy()
            pd.concat([stage_table(stage, t.refs, "alpha_mrad").assign(subset="all"), stage_table(
                stage[weak], t.refs[weak], "alpha_mrad").assign(subset="weak")]).to_csv(out / "stages.csv", index=False)
            cuts = SC.cutoff_table(ev, t.refs, family, t.n_families)
            SC.recall_curve(cuts).to_csv(out / "curve.csv", index=False, float_format="%.7g")
            keep = ("threshold", "fp_per_frame", "weak_recall", "recall", "precision", "f1", "strength_recall")
            summary["frozen_marks"] = {k: {c: float(v) for c, v in _at_threshold(cuts, thr).items() if c in keep}
                                       for k, thr in frozen["thresholds"].items()}
            # Descriptive only: cutoffs that reach given rates on this split.
            summary["descriptive_rates"] = {f"{r:g}": {c: float(v) for c, v in SC.cutoff_at_rate(cuts, r).items()
                                                       if c in keep} for r in e["fp_marks"]}
            atomic_parquet(cuts[["threshold", "fp_per_frame", "weak_recall", "recall", "precision"]].iloc[
                np.unique(np.searchsorted(cuts["fp_per_frame"], np.arange(0, 200.01, 0.05)).clip(0, len(cuts) - 1))],
                out / "rates.parquet")
        exact = MT.ranked_point(counted, t.refs, t.n_families)
        binned = ranked_draws(counted, t.refs, t.n_families, m)
        for k, v in exact.items():
            if abs(v - binned[k][0]) > BIN_TOLERANCE:
                raise RuntimeError(f"{name}: binned {k} differs from the exact value by {abs(v - binned[k][0]):.2g}")
            draws[k + suffix] = np.r_[v, binned[k][1:]]
        operating = operating_draws(table, t.n_families, m, t.eligible)
        draws |= {k + suffix: v for k, v in operating.items()}
        summary["metrics" + suffix] = {k: float(v) for k, v in exact.items()} | {
            k: float(v[0]) for k, v in operating.items()}
    np.savez_compressed(out / "draws.npz", **{k: v.astype(np.float64) for k, v in draws.items()})
    write_json(out / "summary.json", summary)
    return summary


def _at_threshold(table: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Counts of the prefix ``score >= threshold`` for a threshold that need not occur in the table."""
    return table[table["threshold"] >= threshold].iloc[-1].to_dict()


def score_locked(s: Settings, split: str, pool: Executor | None) -> dict[str, Any]:
    """All locked pipelines on one split (test, or validation for the example frames and the overview).

    .. code-block:: python

        score_locked(s, "test", pool)["E4-s0@nms2"]["metrics"]["weak_recall"]
    """
    lock = verify_lock(s)
    t, out = load_tables(s, split), {}
    names = lock["content"]["pipelines"]
    for system in dict.fromkeys(v["system"] for v in names.values()):
        maxima, record = load_maxima(s, system, split)
        if system != "FCUNet" and record["checkpoint_sha256"] != lock["content"]["checkpoints"][system]:
            raise RuntimeError(f"{system}: maxima come from another checkpoint than the locked one")
        out |= {name: score_pipeline(s, split, name, t, maxima, record, lock, pool)
                for name, v in names.items() if v["system"] == system}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts and verdict
# ---------------------------------------------------------------------------------------------------------------------


REPORTED = ("weak_recall", "ap", "irap", "fp_per_frame", "tp_per_frame", "fn_per_frame", "precision", "recall", "f1",
            "strength_recall", "strong_recall", "mae_px", "rmse_px", "pair_recall", "duplicate_rate",
            "near_duplicate_rate", "ignored_per_frame", "matched_fraction_before_exclusions", "munshi_accuracy")


def contrasts(lock: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, tuple[list[str], list[str]]]:
    """The primary and the three secondary contrasts as lists of pipelines (seed by seed).

    .. code-block:: python

        contrasts(lock, [0, 1])["primary"]   # (['E6-s0@nms2', 'E6-s1@nms2'], ['FCUNet-height@nms3'])
    """
    c, control = lock["content"], lock["content"]["controlled"]
    arm = {a: [n for n in control if n.startswith(f"{a}-")] for a in ARMS}
    return {"primary": (c["selected"]["spotiflow"], [c["selected"]["fcunet"]]), "E5-E4": (arm["E5"], arm["E4"]),
            "E6-E4": (arm["E6"], arm["E4"]), "E5-E6": (arm["E5"], arm["E6"])}


def paired(draws_a: Sequence[Mapping[str, np.ndarray]], draws_b: Sequence[Mapping[str, np.ndarray]], metric: str
           ) -> dict[str, Any]:
    """Seed-mean difference ``A - B`` with its paired family interval, and the difference of every seed.

    A single comparator is used for every seed of ``A``.

    .. code-block:: python

        paired([seed0, seed1], [fcunet], "weak_recall")["low"]
    """
    a = np.stack([d[metric] for d in draws_a])
    b = np.stack([d[metric] for d in (draws_b if len(draws_b) == len(draws_a) else list(draws_b) * len(draws_a))])
    difference = a - b
    mean = difference.mean(axis=0)
    return {"metric": metric, "a": float(a[:, 0].mean()), "b": float(b[:, 0].mean()), "difference": float(mean[0]),
            **MT.summary_interval(mean[1:]), "draws": len(mean) - 1,
            **{f"difference_seed{k}": float(d[0]) for k, d in enumerate(difference)}}


def verdict(rows: Mapping[str, Mapping[str, Any]], win: Mapping[str, float], fp_a: Sequence[float], fp_b: float
            ) -> dict[str, Any]:
    """The practical win criterion fixed before results; a missed margin is not evidence of equivalence.

    .. code-block:: python

        verdict(rows, {"weak_recall_points": 3, "ap_loss": 0.01, "fp_relative": 0.1}, [48.0, 51.0], 50.0)["win"]
    """
    weak, ap, mean = rows["weak_recall"], rows["ap"], float(np.mean(fp_a))
    comparable = (abs(mean - fp_b) <= win["fp_relative"] * fp_b) if fp_b > 0 else mean == 0
    checks = {"weak_recall_gain": bool(100 * weak["difference"] >= win["weak_recall_points"]),
              "interval_above_zero": bool(weak["low"] > 0), "ap_not_lower": bool(ap["difference"] >= -win["ap_loss"]),
              "fp_rates_comparable": bool(comparable)}
    better = weak["low"] > 0 and rows["fp_per_frame"]["high"] < 0
    return {"checks": checks, "win": all(checks.values()), "fp_per_frame_spotiflow_mean": mean,
            "fp_per_frame_spotiflow_seeds": list(map(float, fp_a)), "fp_per_frame_fcunet": float(fp_b),
            "fp_relative_difference": (mean - fp_b) / fp_b if fp_b > 0 else None,
            "better_recall_and_fewer_fp": bool(better),
            "note": "a missed criterion does not establish equivalence" if not all(checks.values()) else None}


def _strata_contrast(a: list[pd.DataFrame], b: list[pd.DataFrame], m: np.ndarray) -> pd.DataFrame:
    """Recall, weak recall and FP per frame of A and B in every group, with paired intervals of the difference."""
    keys = ["group", "level", "alpha"]
    n_families = m.shape[1]
    index = pd.concat([x[keys] for x in (*a, *b)]).drop_duplicates().sort_values(keys).reset_index(drop=True)
    lookup = pd.MultiIndex.from_frame(index)

    def matrices(x: pd.DataFrame) -> dict[str, np.ndarray]:
        cell = lookup.get_indexer(pd.MultiIndex.from_frame(x[keys])) * n_families + x["family"].to_numpy()
        return {c: np.bincount(cell, weights=x[c], minlength=len(index) * n_families).reshape(-1, n_families)
                for c in ("n", "found", "weak_n", "weak_found", "frames", "fp")}

    def rates(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        t = {k: v @ m.T for k, v in x.items()}
        with np.errstate(divide="ignore", invalid="ignore"):
            return {"recall": t["found"] / t["n"], "weak_recall": t["weak_found"] / t["weak_n"],
                    "fp_per_frame": t["fp"] / t["frames"]}

    ma, mb = [matrices(x) for x in a], [matrices(x) for x in b]
    ra = [rates(x) for x in ma]
    rb = [rates(x) for x in mb] * (len(ra) // len(mb))
    out = index.assign(references=ma[0]["n"].sum(axis=1), weak_references=ma[0]["weak_n"].sum(axis=1),
                       frames=ma[0]["frames"].sum(axis=1), families=((ma[0]["n"] > 0) | (ma[0]["frames"] > 0)).sum(1),
                       found_a=np.mean([x["found"].sum(axis=1) for x in ma], axis=0),
                       found_b=np.mean([x["found"].sum(axis=1) for x in mb], axis=0),
                       fp_a=np.mean([x["fp"].sum(axis=1) for x in ma], axis=0),
                       fp_b=np.mean([x["fp"].sum(axis=1) for x in mb], axis=0))
    enough = out["families"].to_numpy() >= MIN_FAMILIES
    for name in ("recall", "weak_recall", "fp_per_frame"):
        va, vb = (np.mean([x[name] for x in r], axis=0) for r in (ra, rb))
        d = va - vb
        out[f"{name}_a"], out[f"{name}_b"], out[f"{name}_difference"] = va[:, 0], vb[:, 0], d[:, 0]
        bounds = np.full((len(d), 2), np.nan)
        usable = enough & np.isfinite(d[:, 0])
        if usable.any():
            bounds[usable] = np.nanpercentile(d[usable, 1:], [2.5, 97.5], axis=1).T
        out[f"{name}_low"], out[f"{name}_high"] = bounds.T
    return out


def historical_families(s: Settings, frames: pd.DataFrame) -> np.ndarray:
    """Family indices of the previously inspected test examples (from the case list of the A8 package).

    .. code-block:: python

        historical_families(s, test_frames)
    """
    cases = pd.read_csv(s.layout.project / "reports/sf-bragg-a8/visual_review_data/cases.csv", dtype=str)
    uuids = cases.loc[cases["case_id"].isin(s.r3["cases"]["historical_test"]), "uuid"]
    return np.unique(frames.loc[frames["uuid"].isin(uuids), "family"].to_numpy())


def compare(s: Settings, split: str = "test") -> dict[str, Any]:
    """Contrasts, strata, sensitivity analyses, common-rate comparison and verdict from the saved pipeline tables.

    .. code-block:: python

        compare(s)["verdict"]["win"]
    """
    lock, e = verify_lock(s), s.r3["evaluation"]
    folder, out = s.layout.root / "evaluation" / split, s.layout.root / "evaluation" / split / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    names = list(lock["content"]["pipelines"])
    summaries = {n: read_json(folder / n / "summary.json") for n in names}
    draws = {}
    for n in names:
        if summaries[n]["identity"]["lock"] != lock["content_sha256"]:
            raise RuntimeError(f"{n} was scored under another lock")
        with np.load(folder / n / "draws.npz") as z:
            draws[n] = {k: z[k] for k in z.files}
    tables = {n: pd.read_parquet(folder / n / "frames.parquet") for n in names}
    frames = tables[names[0]]
    n_families = int(frames["family"].max()) + 1
    m = multiplicities(n_families, int(e["bootstrap"]["draws"]), int(e["bootstrap"]["seed"]))
    rows, strata, exchanged = [], [], []
    for key, (a, b) in contrasts(lock, s.r3["seeds"]).items():
        metrics = [k for k in REPORTED if all(k in draws[n] for n in (*a, *b))]
        rows += [{"contrast": key, "matching_px": 2.0, **paired([draws[n] for n in a], [draws[n] for n in b], k)}
                 for k in metrics]
        rows += [{"contrast": key, "matching_px": 1.0} | paired([draws[n] for n in a], [draws[n] for n in b],
                                                                f"{k}_1px") | {"metric": k}
                 for k in ("weak_recall", "ap", "irap", "fp_per_frame", "recall", "precision", "pair_recall")]
        strata.append(_strata_contrast(*([pd.read_parquet(folder / n / "strata.parquet") for n in x]
                                         for x in (a, b)), m).assign(contrast=key))
        exchanged += _exchanged(folder, frames, key, a, b, split, s)
    effects, strata = pd.DataFrame(rows), pd.concat(strata, ignore_index=True)
    effects.to_csv(out / "contrasts.csv", index=False)
    strata.to_csv(out / "strata.csv", index=False)
    pd.DataFrame(exchanged).to_csv(out / "recovered_and_missed.csv", index=False)
    a, (b,) = contrasts(lock, s.r3["seeds"])["primary"]
    primary = effects[(effects["contrast"] == "primary") & (effects["matching_px"] == 2.0)].set_index("metric")
    result = {"split": split, "lock": lock["content_sha256"], "utc": utc(), "selected": lock["content"]["selected"],
              "verdict": verdict(primary.to_dict("index"), e["win"], [summaries[n]["metrics"]["fp_per_frame"]
                                                                      for n in a],
                                 summaries[b]["metrics"]["fp_per_frame"]),
              "common_rate": _common_rate(folder, a, b, summaries),
              "seed_sensitivity": _seed_sensitivity(s, lock, summaries)}
    if split == "test":
        result["without_inspected_families"] = _without_inspected(s, folder, tables, draws, lock, e)
    write_json(out / "comparison.json", result)
    return result


def _exchanged(folder: Path, frames: pd.DataFrame, key: str, a: list[str], b: list[str], split: str, s: Settings
               ) -> list[dict[str, Any]]:
    """References found by only one side of a contrast, per frame and seed, overall and among the weak quarter."""
    t = SC.reference_attributes(load_labels(s, split).references, split_frames(load_manifest(s), split),
                                s.v2["evaluation"]["weak_percentile"], s.v2["evaluation"]["strong_percentile"])
    rows = []
    for k, x in enumerate(a):
        y = b[k] if len(b) == len(a) else b[0]
        fa, fb = (np.isfinite(np.load(folder / n / "found.npy")) for n in (x, y))
        for subset, use in (("all", np.ones(len(t), bool)), ("weak", t["weak"].to_numpy())):
            for alpha in (0, *sorted(frames["alpha_mrad"].unique())):
                keep = use & ((t["alpha_mrad"].to_numpy() == alpha) | (alpha == 0))
                n = len(frames) if alpha == 0 else int((frames["alpha_mrad"] == alpha).sum())
                rows.append({"contrast": key, "a": x, "b": y, "subset": subset, "alpha_mrad": alpha, "frames": n,
                             "references": int(keep.sum()), "both": int((fa & fb & keep).sum()),
                             "only_a": int((fa & ~fb & keep).sum()), "only_b": int((~fa & fb & keep).sum()),
                             "neither": int((~fa & ~fb & keep).sum()),
                             "recovered_per_frame": float((fa & ~fb & keep).sum() / n),
                             "missed_per_frame": float((~fa & fb & keep).sum() / n)})
    return rows


def _common_rate(folder: Path, a: list[str], b: str, summaries: Mapping[str, Any]) -> dict[str, Any]:
    """Weak recall of both systems at each other's realized FP rate; cutoffs read from the scored split itself."""
    rates = {n: pd.read_parquet(folder / n / "rates.parquet") for n in (*a, b)}
    realized = {n: summaries[n]["metrics"]["fp_per_frame"] for n in (*a, b)}

    def at(n: str, rate: float) -> dict[str, float]:
        return {k: float(v) for k, v in SC.cutoff_at_rate(rates[n], rate).items()}

    support = min(float(r["fp_per_frame"].max()) for r in rates.values())
    return {"note": "descriptive; deployed cutoffs are unchanged", "shared_fp_per_frame_support": support,
            "at_fcunet_rate": {n: at(n, realized[b]) for n in (*a, b)},
            "at_mean_spotiflow_rate": {n: at(n, float(np.mean([realized[x] for x in a]))) for n in (*a, b)}}


def _seed_sensitivity(s: Settings, lock: Mapping[str, Any], summaries: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    groups = {f"{a} (controlled)": [n for n in lock["content"]["controlled"] if n.startswith(f"{a}-")] for a in ARMS}
    for label, names in (groups | {"selected": lock["content"]["selected"]["spotiflow"]}).items():
        for metric in ("weak_recall", "ap", "irap", "fp_per_frame", "recall", "precision"):
            v = [summaries[n]["metrics"][metric] for n in names]
            rows.append({"pipelines": label, "metric": metric, **{f"seed{k}": x for k, x in zip(
                s.r3["seeds"], v, strict=True)}, "range": max(v) - min(v)})
    return rows


def _without_inspected(s: Settings, folder: Path, tables: Mapping[str, pd.DataFrame], draws: Mapping[str, Any],
                       lock: Mapping[str, Any], e: Mapping[str, Any]) -> dict[str, Any]:
    """The primary contrast without the families of the six previously inspected frames (operating metrics)."""
    a, (b,) = contrasts(lock, s.r3["seeds"])["primary"]
    frames = tables[b]
    n_families = int(frames["family"].max()) + 1
    out = historical_families(s, split_frames(load_manifest(s), "test"))
    keep = np.setdiff1d(np.arange(n_families), out)
    m = multiplicities(n_families, int(e["bootstrap"]["draws"]), int(e["bootstrap"]["seed"]), keep)
    refs = load_tables(s, "test")
    some = {n: operating_draws(tables[n], n_families, m, refs.eligible) for n in (*a, b)}
    return {"excluded_families": len(out), "families": len(keep), "frames": int(np.isin(
        frames["family"].to_numpy(), keep).sum()), "effects": [paired([some[n] for n in a], [some[b]], k)
                                                               for k in REPORTED if k in some[b] and k in draws[b]]}
