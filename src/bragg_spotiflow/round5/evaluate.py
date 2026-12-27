"""The CPU job after the lock: test labels, scoring of every system, paired family bootstrap, contrasts and verdicts.

Every system-split pair is one independent task, so they run side by side. Nothing is selected here: the systems,
cutoffs, common recall and comparisons come from the lock.

.. code-block:: python

    open_test_labels(s, 32)
    score_all(s, verify_lock(s), workers=8)
    analyze(s, verify_lock(s), workers=8)["verdicts"]["C2"]["verdict"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.a8.scoring import associate
from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.round3.scoring import frame_bounds, matched_references
from bragg_spotiflow.round4.data import panel_positions, split_tables
from bragg_spotiflow.round4.evaluate import open_test_labels
from bragg_spotiflow.round4.froc import interval
from bragg_spotiflow.round5 import audit, decisions
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.settings import Settings, fit_name, load_settings, receipt, write_receipt
from bragg_spotiflow.train import decode_pool

STATUS = np.array(["fp", "tp", "ignored"], object)


def statistics_folder(s: Settings) -> Path:
    """Folder of the bootstrap draws, contrasts and verdicts."""
    return s.layout.evaluation / "statistics"


def matched_recall(s: Settings, system: str, seed: int, t: SC.SplitTables, target: float) -> dict[str, Any]:
    """Every group's value where a scored system reaches the common recall; kept as ``matched.json``.

    .. code-block:: python

        matched_recall(s, "B1", 0, t, 0.35)["scopes"]["all"]["bright_fp"]
    """
    folder = SC.result_folder(s, system, seed, t.ctx.split)
    ev = pd.read_parquet(folder / "events.parquet")
    one = np.ones((1, t.ctx.n_families), np.int64)
    out: dict[str, Any] = {"target": float(target), "scopes": {}}
    for angle in (None, *s.r5["angles"]):
        curves = SC.curves_of(s, t, ev, angle)
        out["scopes"]["all" if angle is None else str(angle)] = {
            k: float(v[0]) for k, v in curves.at_recall(one, target).items() if not k.startswith("k_")}
        if angle is None:
            out["cutoff"] = curves.recall_cutoff(target)
    write_json(folder / "matched.json", out)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# One system on one split
# ---------------------------------------------------------------------------------------------------------------------


def draws(s: Settings, t: SC.SplitTables, ev: pd.DataFrame, target: float, cutoff: float, recall_cutoff: float,
          fitted: np.ndarray) -> dict[str, np.ndarray]:
    """The point estimate (row 0) and every family draw of all bootstrapped quantities of one system.

    ``<group>@50_<scope>`` at the ranked budget, ``<group>@r`` at the common recall, ``<group>@cut`` at the frozen
    validation cutoff, ``<group>@rcut`` at the validation cutoff of the common recall, ``ap``. The scope ``fit`` holds
    the frames of the mask ``fitted``: those with a lattice fit of the baseline.

    .. code-block:: python

        draws(s, t, ev, 0.35, -0.2, -0.1, fitted)["weak@50_all"][1:].std()
    """
    e = s.r5["evaluation"]
    n = t.ctx.n_families
    m = np.vstack([np.ones((1, n)), bootstrap_multiplicity(n, int(e["bootstrap"]["draws"]),
                                                           int(e["bootstrap"]["seed"]))]).astype(np.int64)
    out: dict[str, np.ndarray] = {}
    skip = ("supported", "k_low", "k_high", "x_low", "x_high")
    scopes: dict[str, Any] = {"all": None, **{str(a): a for a in s.r5["angles"]}, "fit": fitted}
    for scope, frames in scopes.items():
        curves = SC.curves_of(s, t, ev, frames)
        out |= {f"{k}@50_{scope}": v for k, v in curves.at_budget(m, float(e["budget"])).items() if k not in skip}
        if scope == "all":
            out["ap"] = curves.ap(m)
            out |= {f"{k}@r": v for k, v in curves.at_recall(m, target).items() if k not in skip}
            out |= {f"{k}@cut": v for k, v in curves.at_threshold(m, cutoff).items()}
            out |= {f"{k}@rcut": v for k, v in curves.at_threshold(m, recall_cutoff).items()}
    return out


def score_system(job: tuple[str, str, int, str, str]) -> str:
    """Score one system on one split completely (a pool task); finished work is kept.

    On test the lock must verify, and the inference must have been made under it.

    .. code-block:: python

        score_system((str(s.config_path), "B0.R3", 0, "validation", ""))
    """
    config, system, seed, split, lock_sha = job
    s = load_settings(config)
    unit = f"scored-{fit_name(system, seed)}-{split}"
    done = receipt(s, unit)
    if done is not None and done["record"]["lock"] == lock_sha:
        return unit
    if split == "test":
        inference = receipt(s, f"test-{fit_name(system, seed)}")
        if inference is None or inference["record"]["lock"] != lock_sha:
            raise RuntimeError(f"test inference of {fit_name(system, seed)} is missing or was made under another lock")
    t = SC.split_context(s, split)
    folder = SC.result_folder(s, system, seed, split)
    if split == "test" or receipt(s, f"events-{fit_name(system, seed)}-{split}") is None:
        SC.score_events(s, system, seed, t)
    target = float(decisions.decision(s, "recall_target")["value"])
    own = matched_recall(s, system, seed, t, target)
    if split == "test":
        # Every threshold comes from the lock, never from a file that could have changed since.
        content = read_json(s.layout.lock_path)["content"]
        cutoffs, recall_cutoff = (content[k][fit_name(system, seed)] for k in ("cutoffs", "recall_cutoffs"))
    else:
        cutoffs = {k: v["threshold"] for k, v in SC.points(s, system, seed, split)["cutoffs"].items()}
        recall_cutoff = own["cutoff"]
    main = f"{s.r5['evaluation']['budget']:g}"
    SC.score_details(s, system, seed, t, cutoffs, target, recall_cutoff)
    outputs = [p for p in sorted(folder.iterdir()) if p.suffix in (".json", ".csv", ".parquet", ".npy")]
    if split == "test":
        ev = pd.read_parquet(folder / "events.parquet")
        path = statistics_folder(s) / f"{fit_name(system, seed)}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        fitted = SC.fitted_frames(s, seed, split, len(t.ctx.frames))
        np.savez(tmp, **draws(s, t, ev, target, float(cutoffs[main]), recall_cutoff, fitted))
        tmp.replace(path)
        outputs.append(path)
    write_receipt(s, unit, "evaluation", outputs, {"system": system, "seed": seed, "split": split, "lock": lock_sha})
    return unit


def historical_seeds(s: Settings) -> list[tuple[str, int]]:
    """Round 4 detectors with saved validation maxima (a missing one is reported, never retrained).

    .. code-block:: python

        historical_seeds(s)       # [('M0', 0), ('M0', 1), ('M7', 0), ('M7', 1)]
    """
    return [(d, k) for d in SC.HISTORICAL for k in s.r5["seeds"]
            if SC.proposals_path(s, d, k, "validation").is_file()]


def score_all(s: Settings, lock: Mapping[str, Any], workers: int) -> list[str]:
    """Score all validation and test systems and the historical validation outputs, test first (the longest tasks).

    .. code-block:: python

        score_all(s, verify_lock(s), 8)
    """
    sha, config = lock["content_sha256"], str(s.config_path)
    # The measured classes of all references are made once, before the tasks that share them start.
    with decode_pool(workers) as pool:
        for split in ("validation", "test"):
            SC.split_context(s, split, None, pool)
    first = [(config, n, k, "validation", sha) for n, k in decisions.systems(s, "validation") + historical_seeds(s)]
    second = [(config, n, k, "test", sha) for n, k in map(tuple, lock["content"]["systems"])]
    done = []
    with decode_pool(workers) as pool:
        for unit in pool.map(score_system, [*second, *first]):
            print(f"  {unit}", flush=True)
            done.append(unit)
    return done


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts
# ---------------------------------------------------------------------------------------------------------------------


def load_draws(s: Settings, system: str, seed: int) -> dict[str, np.ndarray]:
    """Saved draws of a system; row 0 is the point estimate."""
    with np.load(statistics_folder(s) / f"{fit_name(system, seed)}.npz") as z:
        return {k: z[k] for k in z.files}


def effect(first: Sequence[np.ndarray], second: Sequence[np.ndarray], relative: bool = False) -> dict[str, Any]:
    """Paired effect of two systems from their per-seed draws (row 0 = point): seeds, mean, interval, valid draws.

    ``relative`` gives the fractional reduction ``1 - first / second``; a zero baseline makes a draw unusable.

    .. code-block:: python

        effect([a0, a1], [b0, b1])["low"]
    """
    parts = []
    for a, b in zip(first, second, strict=True):
        with np.errstate(divide="ignore", invalid="ignore"):
            parts.append(np.where(b > 0, 1.0 - a / b, np.nan) if relative else a - b)
    values = np.stack(parts)
    mean = values.mean(axis=0)
    return {"delta": float(mean[0]), "seeds": [float(v) for v in values[:, 0]],
            "first": [float(a[0]) for a in first], "second": [float(b[0]) for b in second]} | interval(mean[1:])


# Verdict names of the bootstrapped quantities.
ALIASES = {"weak": "weak@50_all", "pair_primary": "pair_primary@50_all", "strong_quarter": "strong_quarter@50_all",
           "ap": "ap", "bright_recall": "bright_ref@r"}


def contrast_table(s: Settings, first: str, second: str) -> dict[str, dict[str, Any]]:
    """Every paired effect ``first - second``; bright rates also as fractional reductions.

    .. code-block:: python

        contrast_table(s, "B0.R3", "B0.R1")["weak"]["low"]
    """
    a, b = ([load_draws(s, n, k) for k in s.r5["seeds"]] for n in (first, second))
    out = {key: effect([d[key] for d in a], [d[key] for d in b]) for key in a[0]}
    for name in ("bright_fp", "brightest_fp", "bright_C_fp"):
        for where in ("r", "50_all", "cut", "rcut"):
            out[f"{name}_reduction@{where}"] = effect([d[f"{name}@{where}"] for d in a],
                                                      [d[f"{name}@{where}"] for d in b], relative=True)
    return out | {k: out[v] for k, v in ALIASES.items()} | {"bright_reduction": out["bright_fp_reduction@r"]}


# ---------------------------------------------------------------------------------------------------------------------
# Paired changes of single sites and detections
# ---------------------------------------------------------------------------------------------------------------------


def common_sites(t: SC.SplitTables, distance_a: np.ndarray, distance_b: np.ndarray) -> pd.DataFrame:
    """Sites found by both, one or neither system per angle, with the localization of the common ones.

    .. code-block:: python

        common_sites(t, np.load(...), np.load(...)).query("subset == 'weak'")
    """
    refs = t.ctx.refs
    a, b = np.isfinite(distance_a), np.isfinite(distance_b)
    both = a & b
    rows = []
    for angle in sorted(np.unique(t.alphas)):
        for subset in ("all", "weak", "strong_quarter", "visible", "bright_ref"):
            use = refs["alpha_mrad"].to_numpy() == angle
            use = use if subset == "all" else use & refs[subset].to_numpy(bool)
            common = use & both
            row = {"alpha": int(angle), "subset": subset, "sites": int(use.sum()), "both": int(common.sum()),
                   "first_only": int((use & a & ~b).sum()), "second_only": int((use & b & ~a).sum()),
                   "neither": int((use & ~a & ~b).sum())}
            for side, d in (("first", distance_a), ("second", distance_b)):
                row[f"mae_common_{side}_px"] = float(d[common].mean()) if common.any() else np.nan
                row[f"rmse_common_{side}_px"] = float(np.sqrt((d[common] ** 2).mean())) if common.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def transitions(t: SC.SplitTables, first: pd.DataFrame, second: pd.DataFrame, cut_a: float, cut_b: float,
                same_candidates: bool, radius: float = 2.0) -> pd.DataFrame:
    """What becomes of the detections of one system in another, per angle, outcome and measured brightness.

    Both lists are cut at their own threshold. Shared candidates are linked by their exact ID; different detectors by
    one-to-one association of refined positions within ``radius``, and contested links are counted as ambiguous.
    Rows with ``side = second`` start from the reference system (its false positives removed, kept or turned into true
    positives), rows with ``side = first`` from the new one (introduced). ``shifted`` links have another anchor pixel.

    .. code-block:: python

        transitions(t, ev_b1, ev_b0, c1, c0, False).query("side == 'second' and outcome == 'fp' and link == 'none'")
    """
    a, b = (ev[ev["logit"].to_numpy(np.float64) >= c].sort_values(["frame", "rank"]).reset_index(drop=True)
            for ev, c in ((first, cut_a), (second, cut_b)))
    partner = np.full(len(b), -1, np.int64)
    ambiguous = np.zeros(len(b), bool)
    if same_candidates:
        index = pd.MultiIndex.from_frame(a[["frame", "site"]])
        partner = index.get_indexer(pd.MultiIndex.from_frame(b[["frame", "site"]]))
    else:
        n = len(t.ctx.frames)
        ra, rb = (v[["row", "col"]].to_numpy(np.float64) for v in (a, b))
        for (i, j), (k, m) in zip(frame_bounds(b["frame"].to_numpy(), n), frame_bounds(a["frame"].to_numpy(), n),
                                  strict=True):
            if j > i and m > k:
                found, _, contested = associate(rb[i:j], ra[k:m], radius)
                partner[i:j] = np.where(found >= 0, found + k, -1)
                ambiguous[i:j] = contested
    linked = np.flatnonzero(partner >= 0)
    back = np.full(len(a), -1, np.int64)
    back[partner[linked]] = linked
    contested = np.zeros(len(a), bool)
    contested[partner[linked]] = ambiguous[linked]
    parts = []
    for side, own, other, link, unsure in (("second", b, a, partner, ambiguous), ("first", a, b, back, contested)):
        has = link >= 0
        to = np.full(len(own), "none", object)
        to[has] = STATUS[other["status"].to_numpy()[link[has]]]
        moved = np.zeros(len(own), bool)
        for c in ("anchor_row", "anchor_col"):
            moved[has] |= own[c].to_numpy()[has] != other[c].to_numpy()[link[has]]
        parts.append(pd.DataFrame({
            "side": side, "alpha": t.alphas[own["frame"].to_numpy()].astype(int),
            "outcome": STATUS[own["status"].to_numpy()], "bright": own["bright"].to_numpy(bool), "link": to,
            "detections": 1, "shifted": moved, "ambiguous": unsure}))
    keys = ["side", "alpha", "outcome", "bright", "link"]
    return pd.concat(parts, ignore_index=True).groupby(keys, as_index=False).sum()


def _paired_task(job: tuple[str, str, str, int]) -> dict[str, pd.DataFrame]:
    """Common sites and transitions of one comparison and seed on test (a pool task)."""
    config, first, second, seed = job
    s = load_settings(config)
    t = SC.split_context(s, "test")
    main = f"{s.r5['evaluation']['budget']:g}"
    folders = [SC.result_folder(s, n, seed, "test") for n in (first, second)]
    summaries = [read_json(f / "summary.json") for f in folders]
    events = [pd.read_parquet(f / "events.parquet") for f in folders]
    same = SC.proposals_path(s, first, seed, "test") == SC.proposals_path(s, second, seed, "test")
    out = {"common": common_sites(t, *(np.load(f / "match_distance.npy") for f in folders))}
    for name, cut in (("budget", [r["frozen"][main]["cutoff"] for r in summaries]),
                      ("recall", [r["matched_recall"]["cutoff"] for r in summaries])):
        out[f"transitions_{name}"] = transitions(t, *events, *cut, same).assign(threshold=name)
    # Bright reference sites at equal overall recall: which are lost or won.
    found = [matched_references(ev, len(t.ctx.refs), r["matched_recall"]["cutoff"])
             for ev, r in zip(events, summaries, strict=True)]
    out["common_recall"] = common_sites(t, *found)
    keys = {"first": first, "second": second, "seed": seed}
    return {k: v.assign(**keys) for k, v in out.items()}


def analyze(s: Settings, lock: Mapping[str, Any], workers: int) -> dict[str, Any]:
    """Contrasts, verdicts, paired site and detection changes, and the held-out audits of the final detectors.

    Files in :func:`statistics_folder`: ``analysis.json``, ``contrasts.csv``, ``common_sites.csv``,
    ``transitions.csv``, ``coverage.csv``, ``lattice.csv``.

    .. code-block:: python

        analyze(s, verify_lock(s), 8)["verdicts"]
    """
    out = statistics_folder(s)
    rows, contrasts = [], {}
    listed = lock["content"]["comparisons"]
    for c in listed:
        table = contrast_table(s, c["first"], c["second"])
        contrasts[c["name"]] = {k: table[k] for k in (*ALIASES, "bright_reduction", "weak@50_4")}
        rows += [{**c, "metric": k, "delta": v["delta"], "low": v["low"], "high": v["high"], "valid": v["valid"],
                  "draws": v["draws"], **{f"seed{q}": x for q, x in zip(s.r5["seeds"], v["seeds"], strict=True)},
                  **{f"{side}_seed{q}": x for side in ("first", "second")
                     for q, x in zip(s.r5["seeds"], v[side], strict=True)}}
                 for k, v in table.items() if k not in (*ALIASES, "bright_reduction") or k == "ap"]
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    limit = float(s.r5["rules"]["alert_4mrad"])
    alerts = {k: {"delta": v["weak@50_4"]["delta"], "raised": bool(v["weak@50_4"]["delta"] < limit)}
              for k, v in contrasts.items()}
    config = str(s.config_path)
    jobs = [(config, c["first"], c["second"], k) for c in listed for k in s.r5["seeds"]]
    with decode_pool(workers) as pool:
        parts = list(pool.map(_paired_task, jobs))
        for name in ("common", "common_recall"):
            pd.concat([p[name] for p in parts], ignore_index=True).to_csv(out / f"{name}_sites.csv", index=False)
        pd.concat([p[f"transitions_{k}"] for p in parts for k in ("budget", "recall")], ignore_index=True).to_csv(
            out / "transitions.csv", index=False)
        held_out_audits(s, pool)
    record = {"lock": lock["content_sha256"], "contrasts": contrasts, "alerts_4mrad": alerts,
              "verdicts": decisions.verdicts(s, contrasts)}
    write_json(out / "analysis.json", record)
    write_receipt(s, "analysis", "evaluation", [out / f for f in (
        "analysis.json", "contrasts.csv", "common_sites.csv", "common_recall_sites.csv", "transitions.csv",
        "coverage.csv", "lattice.csv")], {"lock": lock["content_sha256"]})
    return record


def held_out_audits(s: Settings, pool: Any) -> None:
    """Candidate bounds and lattice fits on the fixed validation panel: new detectors and historical ones.

    .. code-block:: python

        held_out_audits(s, pool)
    """
    positions = panel_positions(s, split_tables(s, "validation"))
    t = SC.split_context(s, "validation")
    detectors = [(n, k) for n, k in decisions.systems(s, "validation") if SC.parse(n)[1] in ("", "tta")]
    coverage, lattice = [], []
    for name, seed in detectors + historical_seeds(s):
        coverage.append(audit.coverage(s, name, seed, "validation", positions, pool))
        cutoff = SC.points(s, name, seed, "validation")["cutoffs"][f"{s.r5['evaluation']['budget']:g}"]["threshold"]
        lattice.append(audit.lattice_audit(s, name, seed, t, positions, float(cutoff), pool))
    pd.concat(coverage, ignore_index=True).to_csv(statistics_folder(s) / "coverage.csv", index=False)
    pd.concat(lattice, ignore_index=True).to_csv(statistics_folder(s) / "lattice.csv", index=False)


def scored_files(s: Settings, lock: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Scratch index of the raw evidence: proposals, scores, events and draws with sizes and hashes.

    .. code-block:: python

        scored_files(s, lock)[0]["path"]
    """
    rows = []
    for split, listed in (("validation", decisions.systems(s, "validation")),
                          ("test", list(map(tuple, lock["content"]["systems"])))):
        for name, seed in listed:
            paths = {"proposals": SC.proposals_path(s, name, seed, split),
                     "events": SC.result_folder(s, name, seed, split) / "events.parquet"}
            if SC.parse(name)[1] not in ("", "tta"):
                paths["scores"] = SC.scores_path(s, name, seed, split)
            if split == "test":
                paths["draws"] = statistics_folder(s) / f"{fit_name(name, seed)}.npz"
            rows += [{"system": name, "seed": seed, "split": split, "kind": k, "path": str(p),
                      "bytes": p.stat().st_size, "sha256": sha256_file(p)} for k, p in paths.items()]
    return rows


__all__ = ["analyze", "matched_recall", "open_test_labels", "score_all", "score_system"]
