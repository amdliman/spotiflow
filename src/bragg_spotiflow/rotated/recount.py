"""Independent recount of a finished run from its saved lists and references, on the CPU.

Matching, matched rates, resamples and intervals come from :mod:`~bragg_spotiflow.round7.reference`, a second
implementation that shares no code with the scoring. The refined positions, the suppression, strength, AP, IR-AP,
cutoffs, simultaneous intervals and the decision rules are written here a second time, the detailed tables in
:mod:`~bragg_spotiflow.rotated.recount_tables`. All nine lists are recounted, at the three matching radii. Any
difference raises, so nothing is frozen or reported.

Run 2 has frozen cutoffs. The recount checks that they were used and never looks for better ones on its frames.

.. code-block:: python

    verify_run(s, results, workers=128)["problems"]        # []
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import shutil
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.rotated import recount_tables as RT
from bragg_spotiflow.rotated.settings import FITTED, KINDS, RAW, Study, receipt, write_receipt
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7.settings import fit_name

COUNTED = ("all", "weak", "visible", "bright_ref", "bright_fp")
QUANTITIES = (*(f"{k}@50" for k in COUNTED), "strength@50", "bright_fp@recall")
RADII = {"": 2.0, "_1px": 1.0, "_0.5px": 0.5}                   # ending of the saved names and radius in pixels
PUBLISHED = {"": (*QUANTITIES, "pair_primary@50")} | {
    end: tuple(f"{k}@50{end}" for k in ("all", "weak", "pair_primary")) for end in RADII if end}
GAIN = {"pair_primary": "pair"}                                 # name of the close pairs in the reference module
CARD = {"recall": "all@50", "weak_recall": "weak@50", "visible_recall": "visible@50", "strength_recall": "strength@50",
        "bright_fp": "bright_fp@50", "recall_1px": "all@50_1px", "recall_0.5px": "all@50_0.5px",
        "pair_recall": "pair_primary@50", "pair_recall_1px": "pair_primary@50_1px"}
AREA = {"count_ap": 0, "ir_ap": 1}
AT_CUTOFF = {"precision": "precision", "recall_at_cutoff": "recall", "f1": "f1"}               # columns of `counts`
COLUMN = {q: (end, i) for end, names in PUBLISHED.items() for i, q in enumerate(names)}
SYSTEM_OF = {v: k for k, v in RAW.items()}
TOLERANCE = 1e-9
ROWS = 48                                                       # bootstrap rows per task
PORT = ("port_relative_l2", "repeat_distance_ratio", "spread_ratio", "map_mean_z", "map_max_z", "peak_ap_difference")


# ---------------------------------------------------------------------------------------------------------------------
# One list in one view
# ---------------------------------------------------------------------------------------------------------------------


def read_list(root: Path, system: str, seed: int, first: int, last: int) -> pd.DataFrame:
    """Surviving detections of a list; a raw list is read from the proposals of its system with the raw positions.

    .. code-block:: python

        read_list(root, "ordinary-raw", 0, 0, 100)[["row", "col"]]
    """
    if system not in SYSTEM_OF:
        return R.read_fit(root, system, seed, first, last)
    t = R.read_range(root / "proposals" / f"{SYSTEM_OF[system]}-s{seed}_primary.parquet", first, last)
    return R.read_fit(root, system, seed, first, last, raw=t.assign(row=t["raw_row"], col=t["raw_col"]))


def _match_task(job: tuple[Path, str, int, tuple[int, int, int], Path, Mapping[str, float]]) -> list[str]:
    """Match some frames again at every radius, save their rankings, and compare the saved matches and the outcome of
    every site at the frozen cutoffs."""
    root, system, seed, span, out, cutoffs = job
    first, last, offset = span
    data, name = R.read_sites(root, first, last), f"{system}-s{seed}"
    frames = data["frames"]
    strength = R.read_range(root / "references" / "primary_sites.parquet", first, last)["I_G"].to_numpy(np.float64)
    chosen = np.arange(first, min(last, len(frames)))
    own, pairs = read_list(root, system, seed, first, last), R.close_pairs(data, 2.5, 4.0)
    mask = np.zeros(len(frames), bool)
    mask[chosen] = True
    share = strength / np.maximum(np.bincount(data["sites"]["frame"], weights=strength, minlength=len(frames)),
                                  1e-300)[data["sites"]["frame"].to_numpy()]
    near, problems = RT.nearest(own, data, chosen), []
    for end, radius in RADII.items():
        matched = R.match_all(own, data, radius, chosen)
        kind, status = frames["kind"].to_numpy()[matched["frame"].to_numpy()], matched["status"].to_numpy()
        site = matched["site"].to_numpy()
        for k in KINDS:
            r = R.replay(own, matched, data, pairs, k, radius, mask)
            counted = (status != R.IGNORED) & (kind == k)
            gain = np.where(status[counted] == R.TRUE, share[site[counted]] if len(share) else 0.0, 0.0)
            order = np.argsort(-own["score"].to_numpy(np.float64)[matched["detection"].to_numpy()[counted]],
                               kind="stable")
            _save(out / f"{k}{end}-{first:06d}.npz", r, gain[order])
        problems += RT.match_problems(root, name, end, radius, own, matched, near, data, span)
        if not end:
            problems += RT.outcome_problems(root, name, own, matched, near, data, cutoffs, offset)
    return problems


def _pair_task(job: tuple[Path, tuple[int, int, int], float]) -> list[str]:
    root, span, longest = job
    return RT.pair_problems(root, R.read_sites(root, *span[:2]), span, longest)


def _table_task(job: tuple[Any, ...]) -> list[tuple[str, pd.DataFrame]]:
    """Rebuild some rows of the detailed tables from the saved matches."""
    kind, *arguments = job
    if kind == "flow":
        return [("flow", RT.flow_again(*arguments))]
    names = ("counts", "center_errors") if kind == "counts" else ("rescues", "pair_rescues")
    return list(zip(names, (RT.counts_again if kind == "counts" else RT.rescues_again)(*arguments), strict=True))


def _save(path: Path, r: R.Replay, strength: np.ndarray) -> None:
    np.savez(path, score=r.score, family=r.family, frames=r.frames, strength=strength,
             **{f"gain_{g}": v for g, v in r.gains.items()}, **{f"total_{g}": v for g, v in r.totals.items()})


def _load(folder: Path, kind: str) -> tuple[R.Replay, np.ndarray]:
    """The ranking of a view from its pieces, and the strength share that every detection finds."""
    parts, strength = [], []
    for path in sorted(folder.glob(f"{kind}-*.npz")):
        with np.load(path) as z:
            parts.append(R.Replay(z["score"], z["family"], {k[5:]: z[k] for k in z.files if k.startswith("gain_")},
                                  np.empty(0, int), z["frames"],
                                  {k[6:]: z[k] for k in z.files if k.startswith("total_")}))
            strength.append(z["strength"])
    order = np.argsort(-np.concatenate([p.score for p in parts]), kind="stable")
    return R.join(parts), np.concatenate(strength)[order]


def needed(r: R.Replay, budget: float, target: float = math.nan) -> int:
    """How many detections of a ranking decide its values at a budget and at a recall, however the families are drawn.

    Once every family has more than ``budget`` false positives per frame and found more than ``target`` of its sites,
    so has every weighted mean of the families. Of several lists with the same false positives the longest counts, so
    one more false positive of every family is kept as well. All detections count if a family never gets there.

    .. code-block:: python

        needed(r, 50.0, 0.41) <= len(r.score)
    """
    last = 0
    for f in range(len(r.frames)):
        own, goals = np.flatnonzero(r.family == f), []
        if r.frames[f]:
            goals.append((r.gains["fp"], budget * r.frames[f]))
        if math.isfinite(target) and r.totals["all"][f]:
            goals.append((r.gains["all"], target * r.totals["all"][f]))
        for gain, goal in goals:
            beyond = np.flatnonzero(np.cumsum(gain[own]) > goal)
            if not len(beyond):
                return len(r.score)
            last = max(last, int(own[beyond[0]]))
    if not len(r.ends):
        return 0
    crossed = after = int(r.ends[np.searchsorted(r.ends, last)])
    for f in np.flatnonzero(r.frames):
        more = np.flatnonzero((r.family[crossed + 1:] == f) & (r.gains["fp"][crossed + 1:] > 0))
        if not len(more):
            return len(r.score)
        after = max(after, crossed + 1 + int(more[0]))
    return int(r.ends[np.searchsorted(r.ends, after)]) + 1


def _rank_task(job: tuple[Path, str, str, float]) -> None:
    """Join the pieces of a view and keep what :func:`needed` says: the draws repeat only this part."""
    folder, kind, end, target = job
    r, strength = _load(folder, f"{kind}{end}")
    n = needed(r, 50.0, math.nan if end else target)
    _save(folder / f"ranked-{kind}{end}-all.npz", R.Replay(r.score[:n], r.family[:n], {
        k: v[:n] for k, v in r.gains.items()}, r.ends[r.ends < n], r.frames, r.totals), strength[:n])


def positive_frames(root: Path, kind: str) -> np.ndarray:
    """Frames of a view with positive reference strength, per family.

    .. code-block:: python

        positive_frames(root, "Z")
    """
    frames = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["kind", "family"])
    sites = pd.read_parquet(root / "references" / "primary_sites.parquet", columns=["frame", "I_G"])
    total = sites.groupby("frame")["I_G"].sum().reindex(range(len(frames)), fill_value=0.0).to_numpy()
    use = (frames["kind"] == kind).to_numpy() & (total > 0)
    return np.bincount(frames["family"].to_numpy()[use], minlength=int(frames["family"].max()) + 1)


def strength_curve(r: R.Replay, strength: np.ndarray, m: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Strength recall of the empty list and of every whole-score prefix.

    Every positive frame counts equally in its family, and every family with such a frame equally in the mean.

    .. code-block:: python

        strength_curve(r, strength, np.ones(37, int), positive)[-1]
    """
    per = np.divide(m, positive, out=np.zeros(len(m)), where=positive > 0)
    mass = float(m[positive > 0].sum())
    return np.r_[0.0, np.cumsum(strength * per[r.family])[r.ends]] / (mass or math.nan)


def areas(r: R.Replay, strength: np.ndarray, m: np.ndarray, positive: np.ndarray) -> tuple[float, float]:
    """AP and IR-AP as plain sums over every score block.

    .. code-block:: python

        areas(r, strength, np.ones(37, int), positive)
    """
    weight = m[r.family]
    true, false = (R.prefix_counts(r, k, weight) for k in ("all", "fp"))
    precision = np.divide(true, true + false, out=np.zeros(len(true)), where=true + false > 0)
    count = true / max(float(m @ r.totals["all"]), 1e-300)
    return (float((np.diff(count) * precision[1:]).sum()),
            float((np.diff(strength_curve(r, strength, m, positive)) * precision[1:]).sum()))


def best_cutoff(r: R.Replay, budget: float) -> dict[str, float]:
    """The real list with the most sites within the budget; then fewest false positives, then the highest score.

    .. code-block:: python

        best_cutoff(r, 50.0)["cutoff"]
    """
    one = np.ones(len(r.score), int)
    table = pd.DataFrame({"true": R.prefix_counts(r, "all", one), "false": R.prefix_counts(r, "fp", one),
                          "score": np.r_[math.inf, r.score[r.ends]]})
    best = table[table["false"] <= budget * r.frames.sum()].sort_values(
        ["true", "false", "score"], ascending=[False, True, False]).iloc[0]
    return {"cutoff": float(best["score"]), "tp": int(best["true"]), "fp": int(best["false"])}


_RANKING: dict[str, tuple[R.Replay, np.ndarray, np.ndarray]] = {}


def _value_task(job: tuple[Path, Path, str, str, np.ndarray, float]) -> np.ndarray:
    """The :data:`PUBLISHED` quantities of one list, view and radius for some bootstrap rows."""
    root, folder, kind, end, rows, target = job
    key = f"{folder}/{kind}{end}"
    if key not in _RANKING:
        _RANKING.clear()                                        # one ranking at a time keeps the memory small
        _RANKING[key] = *_load(folder, f"ranked-{kind}{end}"), positive_frames(root, kind)
    r, strength, positive = _RANKING[key]
    if end:
        names = [GAIN.get(q.split("@")[0], q.split("@")[0]) for q in PUBLISHED[end]]
        return np.array([R.values(r, m, names, budget=50.0) for m in rows])
    out = []
    for m in rows:
        false = R.prefix_counts(r, "fp", m[r.family])
        out.append([*R.values(r, m, COUNTED, budget=50.0),
                    R.at_budget(false, float(m @ r.frames), strength_curve(r, strength, m, positive), 50.0),
                    *(R.values(r, m, ["bright_fp"], target=target) if math.isfinite(target) else [math.nan]),
                    *R.values(r, m, ["pair"], budget=50.0)])
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------------------
# Decisions, written a second time
# ---------------------------------------------------------------------------------------------------------------------


def interval(per_seed: Sequence[np.ndarray]) -> dict[str, Any]:
    """Estimate, seeds and pointwise 95% interval of the seed mean.

    .. code-block:: python

        interval([d0, d1])["low"]
    """
    # The shared routine expects one more row per omitted family, which this study does not use.
    return R.summarize(per_seed, 0)


def joint_intervals(per_contrast: Sequence[Sequence[np.ndarray]]) -> list[tuple[float, float]]:
    """Simultaneous 95% intervals from the largest standardized deviation in every draw.

    .. code-block:: python

        joint_intervals([[d0, d1], [e0, e1]])[0]
    """
    mean = np.array([np.mean(x, axis=0) for x in per_contrast])
    ok = np.flatnonzero(np.isfinite(mean[:, 1:]).all(axis=0)) + 1
    spread = [float(np.sqrt(((row[ok] - row[ok].mean()) ** 2).sum() / (len(ok) - 1))) for row in mean]
    largest = np.zeros(len(ok))
    for row, sd in zip(mean, spread, strict=True):
        if sd > 1e-15:
            largest = np.maximum(largest, np.abs(row[ok] - row[0]) / sd)
    ordered = np.sort(largest)
    at = 0.95 * (len(ordered) - 1)
    i = min(int(at), len(ordered) - 2)
    factor = ordered[i] + (at - i) * (ordered[i + 1] - ordered[i])
    out = []
    for row, sd, seeds in zip(mean, spread, per_contrast, strict=True):
        flat = sd <= 1e-15
        half = factor * sd if not flat else 0.0 if not np.nan_to_num(np.array(seeds)).any() else math.nan
        out.append((float(row[0] - half), float(row[0] + half)))
    return out


def word(primary: Mapping[str, Any], visible: Mapping[str, Any], bright: Mapping[str, Any],
         errors: Mapping[str, Any], rules: Mapping[str, float]) -> str:
    """The verdict that the declared rule gives.

    .. code-block:: python

        word(primary, visible, bright, errors, s.cfg["rules"])        # 'useful gain'
    """
    def sound(e: Mapping[str, Any]) -> bool:
        return bool(np.isfinite([e["delta"], e["low"], e["high"], *e["seeds"]]).all()) \
            and e["valid"] >= 0.99 * e["draws"]

    if not sound(primary):
        return "unresolved"
    if primary["delta"] >= rules["gain"] and all(v > 0 for v in primary["seeds"]) and primary["low"] > 0:
        rate_known = np.isfinite([errors["delta"], *errors["seeds"]]).all()
        lost = [sound(g) and g["low"] < -rules["guard"] for g in (visible, bright)]
        if any(lost) or (rate_known and errors["delta"] > rules["bright_fp"]):
            return "trade-off"
        return "useful gain" if sound(visible) and sound(bright) and rate_known else "unresolved"
    if primary["high"] < 0:
        return "worse"
    if primary["low"] > 0:
        return "smaller gain"
    return "useful gain excluded" if primary["high"] < rules["gain"] else "uncertain"


def negated(e: Mapping[str, Any]) -> dict[str, Any]:
    """The same effect seen from the other side; the number of valid draws stays its own.

    .. code-block:: python

        negated({"delta": 0.02, "low": 0.01, "high": 0.03, "seeds": [0.02], "valid": 9, "draws": 9})["high"]    # -0.01
    """
    return {"delta": -e["delta"], "low": -e["high"], "high": -e["low"], "seeds": [-x for x in e["seeds"]],
            "valid": e["valid"], "draws": e["draws"]}


def choice(words: Mapping[str, str]) -> str:
    """The selected pipeline from the verdict of every ``new - reference``.

    .. code-block:: python

        choice({"ordinary - spotiflow": "useful gain", ...})
    """
    now = "spotiflow"
    for new in ("ordinary", "diffusion", "advanced"):
        if words[f"{new} - spotiflow"] == "useful gain" and words[f"{new} - {now}"] == "useful gain":
            now = new
    return now


# ---------------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------------


def frozen_cutoff(choices: Mapping[str, Any], system: str, seed: int, kind: str) -> float:
    """The cutoff of a list; that of a raw list belongs to its refined positions.

    .. code-block:: python

        frozen_cutoff(choices, "ordinary-raw", 0, "Z")
    """
    return float(choices["cutoffs"][fit_name(SYSTEM_OF.get(system, system), seed)][kind])


def replay_run(s: Study, results: Sequence[tuple[str, int]], choices: Mapping[str, Any], workers: int
               ) -> dict[str, Any]:
    """Recount every list: values over the bootstrap rows, areas, cutoffs, differing matches and the detailed tables.

    .. code-block:: python

        replay_run(s, lists, choices, 128)["values"]["ordinary-s0", "Z", "_1px"].shape        # (2001, 2)
    """
    root, work, targets = s.layout.root, s.layout.root / "recount", choices["targets"]
    frames = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["family"])
    families, n = int(frames["family"].max()) + 1, len(frames)
    e = s.cfg["evaluation"]
    b, edges, close = e["bootstrap"], e["pair_edges_px"], e["pair_main_px"]
    m = R.bootstrap_rows(families, int(b["draws"]), int(b["seed"]))[:1 + int(b["draws"])]
    cuts = np.unique(np.linspace(0, n, min(n, 64) + 1).astype(int)).tolist()
    of_site = pd.read_parquet(root / "references" / "primary_sites.parquet", columns=["frame"])["frame"].to_numpy()
    if (np.diff(of_site) < 0).any():
        raise RuntimeError("the sites are not sorted by frame")
    spans = [(a, z, int(np.searchsorted(of_site, a))) for a, z in itertools.pairwise(cuts)]
    names = [fit_name(*r) for r in results]
    limits = {fit_name(*r): {k: frozen_cutoff(choices, *r, k) for k in KINDS} for r in results}
    deployed = [r for r in results if r[0] not in SYSTEM_OF]
    rebuild = [("counts", root, *r, limits[fit_name(*r)], e["band"]) for r in results]
    rebuild += [("flow", root, *r, float(radius), limits[fit_name(*r)], close) for r in deployed if r[0] in FITTED
                for radius in e["radii_px"]]
    rebuild += [("rescues", root, *r, base, limits, edges, close) for r in deployed if r[0] != FITTED[0]
                for base in ([r[1]] if r[0] in FITTED else s.seeds)]
    shutil.rmtree(work, ignore_errors=True)
    try:
        with ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
            for name in names:
                (work / name).mkdir(parents=True)
            matches = [x for part in pool.map(_match_task, [
                (root, *r, span, work / fit_name(*r), limits[fit_name(*r)]) for r in results for span in spans])
                for x in part]
            matches += [x for part in pool.map(_pair_task, [(root, span, float(edges[-1])) for span in spans])
                        for x in part]
            # The tables are rebuilt from the saved matches, so they mean something only if those are right.
            parts = [] if matches else [x for part in pool.map(_table_task, rebuild) for x in part]
            keys = [(name, k, end) for name in names for k in KINDS for end in RADII]
            list(pool.map(_rank_task, [(work / name, k, end, targets[k]) for name, k, end in keys]))
            tasks = [(root, work / name, k, end, m[i:i + ROWS], targets[k]) for name, k, end in keys
                     for i in range(0, len(m), ROWS)]
            done = list(pool.map(_value_task, tasks))
            views = [(r, k) for r in results for k in KINDS]
            single = {(fit_name(*r), k): v for (r, k), v in zip(views, pool.map(_single_task, [
                (root, work / fit_name(*r), k, m[[0, 1, len(m) // 2, -1]], frozen_cutoff(choices, *r, k),
                 s.mode == "compare" and r in deployed) for r, k in views]), strict=True)}
            decoded = [x for part in pool.map(_decode_task, [
                (root, *r, a, z, float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"]))
                for r in results if r[0] in FITTED for a, z in itertools.pairwise(cuts)]) for x in part]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    step = math.ceil(len(m) / ROWS)
    return {"values": {key: np.concatenate(done[i * step:(i + 1) * step]) for i, key in enumerate(keys)},
            "single": single, "targets": targets, "matches": matches, "decoded": decoded, "tables": {
                k: pd.concat([t for name, t in parts if name == k], ignore_index=True) for k in RT.KEYS if parts}}


def _single_task(job: tuple[Path, Path, str, np.ndarray, float, bool]) -> dict[str, Any]:
    """Both areas and the counts at the frozen cutoff; ``search`` also finds the best cutoff, on validation only."""
    root, folder, kind, rows, cutoff, search = job
    (r, strength), positive = _load(folder, kind), positive_frames(root, kind)
    listed = r.score >= cutoff
    return {"areas": [areas(r, strength, m, positive) for m in rows],
            "cutoff": best_cutoff(r, 50.0) if search else None,
            "at_cutoff": (int(r.gains["all"][listed].sum()), int(r.gains["fp"][listed].sum()))}


def refined_again(t: pd.DataFrame, alpha: np.ndarray, sigma: float, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Refined positions and whether the flow is used, from the saved anchors and flow vectors with plain formulas.

    The offset is ``sigma (y', x') / (1 + z')``. It is used if it is finite and not longer than ``limit``, and if the
    new position lies on the detector, at least 2 px from its border and outside the direct beam.

    .. code-block:: python

        refined_again(table, np.full(len(table), 2.0), 1.0, 2**0.5)[0]
    """
    volts = 3e5
    wavelength = 12.2643 / math.sqrt(volts * (1 + 0.978476e-6 * volts))                      # electrons, in angstrom
    z, y, x = (t[k].to_numpy(np.float64) for k in ("flow_z", "flow_y", "flow_x"))
    with np.errstate(all="ignore"):
        step = np.column_stack([y, x]) * (sigma / (1.0 + z))[:, None]
        moved = t[["anchor_row", "anchor_col"]].to_numpy(np.float64) + step
        short = np.isfinite(step).all(axis=1) & (np.sqrt((step**2).sum(axis=1)) <= limit)
        inside = ((moved >= 0) & (moved <= 255)).all(axis=1)
        pixel = np.rint(np.where(np.isfinite(moved), moved, -1e6))
        border = np.minimum(pixel, 255 - pixel).min(axis=1) >= 2
        beam = np.sqrt(((pixel - 128) ** 2).sum(axis=1)) > alpha * 1e-3 / (wavelength * 0.02) + 1
    used = short & inside & border & beam
    return np.where(used[:, None], moved, t[["raw_row", "raw_col"]].to_numpy(np.float64)), used


def _decode_task(job: tuple[Path, str, int, int, int, float, float]) -> list[str]:
    """Repeat the refinement of all candidates of some frames, and the ranking and suppression of the first of them."""
    root, system, seed, first, last, sigma, limit = job
    t, name = R.read_range(root / "proposals" / f"{system}-s{seed}_primary.parquet", first, last), f"{system}-s{seed}"
    frames = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["alpha_mrad"])
    alpha, out = frames["alpha_mrad"].to_numpy(np.float64)[t["frame"].to_numpy()], []
    moved, used = refined_again(t, alpha, sigma, limit)
    if not np.array_equal(used, t["status"].to_numpy() == 0):
        out.append(f"{name}: {int((used != (t['status'].to_numpy() == 0)).sum())} candidates have another status")
    if len(t) and not np.abs(moved - t[["row", "col"]].to_numpy(np.float64)).max() <= 1e-4:
        out.append(f"{name}: refined positions differ")
    raw = t[["raw_row", "raw_col"]].to_numpy(np.float64)
    if not np.array_equal(np.rint(raw), t[["anchor_row", "anchor_col"]].to_numpy(np.float64)):
        out.append(f"{name}: an anchor is not the nearest pixel")
    if len(t):
        own = np.flatnonzero(t["frame"].to_numpy() == t["frame"].iloc[0])
        score, points, kept = t["score"].to_numpy(np.float64)[own], raw[own], []
        if not np.array_equal(np.lexsort((points[:, 1], points[:, 0], -score)), np.arange(len(own))):
            out.append(f"{name}: a list is not in rank order")
        for i, p in enumerate(points):
            if not kept or (((points[kept] - p) ** 2).sum(axis=1) >= 4.0).all():
                kept.append(i)
        if not np.array_equal(np.flatnonzero(t["suppressor_2"].to_numpy()[own] < 0), kept):
            out.append(f"{name}: another suppression in frame {int(t['frame'].iloc[0])}")
    return out


def problems_of(s: Study, results: Sequence[tuple[str, int]], run: Mapping[str, Any], choices: Mapping[str, Any]
                ) -> list[str]:
    """Differences between the recount and the published draws, areas, cutoffs, effects and decisions.

    .. code-block:: python

        problems_of(s, lists, replay_run(s, lists, choices, 64), choices)        # []
    """
    out = [*run["matches"], *sorted(set(run["decoded"]))]
    folder, decisions = s.layout.scored, read_json(s.layout.root / "decisions.json")
    counts = pd.read_parquet(folder / "counts.parquet").set_index(["system", "seed", "scope"])

    def differ(have: Any, want: Any) -> bool:
        return not np.allclose(np.asarray(have, float), np.asarray(want, float), rtol=0, atol=TOLERANCE,
                               equal_nan=True)

    for system, seed in results:
        name = fit_name(system, seed)
        with np.load(folder / "draws" / f"{name}_primary.npz") as z:
            for k in KINDS:
                for q, (end, i) in COLUMN.items():
                    if f"{q}|{k}" not in z.files:
                        if np.isfinite(run["values"][name, k, end][:, i]).any():
                            out.append(f"{name} {k}: {q} was not published")
                    elif differ(run["values"][name, k, end][:, i], z[f"{q}|{k}"]):
                        out.append(f"{name} {k}: {q} differs")
                rows = [0, 1, len(z[f"ap|{k}"]) // 2, -1]
                for i, q in enumerate(("ap", "irap")):
                    if differ([a[i] for a in run["single"][name, k]["areas"]], z[f"{q}|{k}"][rows]):
                        out.append(f"{name} {k}: {q} differs")
        for k in KINDS:
            own, one = counts.loc[(system, seed, k)], run["single"][name, k]
            if one["at_cutoff"] != (own["tp"], own["fp"]):
                out.append(f"{name} {k}: other counts at the cutoff")
            if one["cutoff"] and one["cutoff"]["cutoff"] != frozen_cutoff(choices, system, seed, k):
                out.append(f"{name} {k}: another cutoff")
    if s.mode == "compare":
        for k in KINDS:
            low = np.min([run["values"][fit_name("spotiflow", x), k, ""][0, 0] for x in s.seeds])
            if differ(low, choices["targets"][k]):
                out.append(f"another recall target for {k}")
    for k, again in run["tables"].items():
        out += RT.differences(k, again, pd.read_parquet(folder / f"{k}.parquet"), RT.KEYS[k])
    if run["tables"]:
        out += summary_problems(s, results, run)
    return out + decision_problems(s, dict(results), run, decisions)


def paired(run: Mapping[str, Any], seeds: Sequence[int], new: str, reference: str, quantity: str,
           views: Sequence[str] = KINDS) -> list[np.ndarray]:
    """``new - reference`` over the bootstrap rows, one array per seed; the views count equally.

    .. code-block:: python

        paired(run, [0, 1], "ordinary", "spotiflow", "all@50")[0][0]
    """
    a, b = ([values_of(run, x, k, quantity, views) for k in seeds] for x in (new, reference))
    return [x - y for x, y in zip(a, b, strict=True)]


def values_of(run: Mapping[str, Any], system: str, seed: int, quantity: str, views: Sequence[str] = KINDS
              ) -> np.ndarray:
    """A recounted quantity over the bootstrap rows, averaged over views; FCU-Net has only one seed.

    .. code-block:: python

        values_of(run, "fcunet", 1, "all@50")[0]
    """
    end, i = COLUMN[quantity]
    name = fit_name(system, seed if system != "fcunet" else 0)
    return np.mean([run["values"][name, k, end][:, i] for k in views], axis=0)


def summary_problems(s: Study, results: Sequence[tuple[str, int]], run: Mapping[str, Any]) -> list[str]:
    """Differences in the exported summaries: scorecard, flow scorecard, effects and points at the budget.

    Every quantity that this module recounts is checked in both views and in their mean. Rows of other groups (strata,
    single angles, other budgets) come from the same published resamples and are not repeated here.

    .. code-block:: python

        summary_problems(s, lists, run)        # []
    """
    folder, systems, out = s.layout.scored, list(dict.fromkeys(k for k, _ in results)), []
    counts = run["tables"]["counts"].set_index(["system", "seed", "scope"])

    def point(system: str, seed: int, name: str) -> float:
        """The value of a summary column in one seed, both views averaged."""
        seed = seed if system != "fcunet" else 0
        if name in AREA:
            return float(np.mean([run["single"][fit_name(system, seed), k]["areas"][0][AREA[name]] for k in KINDS]))
        if name in AT_CUTOFF:
            return float(np.mean([counts.loc[(system, seed, k), AT_CUTOFF[name]] for k in KINDS]))
        return float(values_of(run, system, seed, CARD[name])[0])

    def check(name: str, rows: list[dict[str, Any]], saved: pd.DataFrame, keys: Sequence[str]) -> None:
        again = pd.DataFrame(rows)
        absent = sorted(set(again.columns) - set(saved.columns))
        out.extend([f"{name}: no column {absent}"] if absent else RT.differences(
            name, again, saved[list(again.columns)], keys, 1e-8))

    saved, rows = pd.read_parquet(folder / "scorecard.parquet"), []
    shown = ("recall", "weak_recall", "visible_recall", "precision", "recall_at_cutoff", "f1", "count_ap",
             "strength_recall", "ir_ap", "bright_fp")
    for system in (*FITTED, "fcunet"):
        if system in systems:
            each = {k: [point(system, seed, k) for seed in s.seeds] for k in shown}
            rows.append({"system": system} | {k: float(np.mean(v)) for k, v in each.items()} | {
                f"{k}_seed{i}": x if system != "fcunet" else math.nan for k, v in each.items()
                for i, x in enumerate(v)})
    check("scorecard", rows, saved, ["system"])

    def described(e: Mapping[str, Any]) -> dict[str, Any]:
        return {**{f"effect_seed{i}": v for i, v in enumerate(e["seeds"])},
                **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}}

    saved, rows, few = pd.read_parquet(folder / "flow_scorecard.parquet"), [], []
    for system in (k for k in FITTED if k in systems):
        for name in saved.loc[saved["system"] == system, "quantity"]:
            both = {side: [point(x, seed, name) for seed in s.seeds]
                    for side, x in (("raw", RAW[system]), ("refined", system))}
            row = {"system": system, "quantity": name} | {k: float(np.mean(v)) for k, v in both.items()}
            if name in CARD:
                rows.append(row | described(interval(paired(run, s.seeds, system, RAW[system], CARD[name]))))
            else:
                few.append(row | {"delta": row["refined"] - row["raw"]})
    wanted = {(k, q) for k in FITTED if k in systems for q in (
        "recall", "recall_1px", "recall_0.5px", "weak_recall", "visible_recall", "pair_recall", "pair_recall_1px",
        "recall_at_cutoff", "precision", "bright_fp", "count_ap", "ir_ap")}
    if set(zip(saved["system"], saved["quantity"], strict=True)) != wanted or len(saved) != len(wanted):
        out.append("flow scorecard: missing, additional or repeated rows")
    known = saved["quantity"].isin(list(CARD))
    check("flow scorecard", rows, saved[known], ["system", "quantity"])
    check("flow scorecard", few, saved[~known], ["system", "quantity"])

    saved, rows = pd.read_parquet(folder / "effects.parquet"), []
    scopes = {"ZF": KINDS, **{k: (k,) for k in KINDS}}
    known = saved["quantity"].isin(list(COLUMN)) & saved["scope"].isin(list(scopes))
    defined = {q for q in COLUMN if q != "bright_fp@recall"}
    for pair in [tuple(c.split(" - ")) for c in read_json(s.layout.root / "decisions.json")["comparisons"]] + [
            (k, RAW[k]) for k in FITTED]:
        if not set(pair) <= set(systems):
            continue
        for scope, views in scopes.items():
            # Without a recall target no value at equal recall exists in that view, nor in the mean.
            targeted = all(np.isfinite(run["targets"][k]) for k in views)
            for q in COLUMN if targeted else defined:
                value = [float(np.mean([values_of(run, x, seed, q, views)[0] for seed in s.seeds])) for x in pair]
                rows.append({"new": pair[0], "reference": pair[1], "quantity": q, "scope": scope,
                             "value_new": value[0], "value_reference": value[1],
                             **described(interval(paired(run, s.seeds, *pair, q, views)))})
    check("effects", rows, saved[known], ["new", "reference", "quantity", "scope"])

    saved, rows = pd.read_parquet(folder / "points.parquet"), []
    names = [q.split("@")[0] for q in QUANTITIES if q.endswith("@50")] + ["pair_primary"]
    saved = saved[(saved["point"] == "50") & saved["scope"].isin(KINDS) & saved["group"].isin(names)]
    for system, seed in results:
        for k in KINDS:
            for q, (end, i) in COLUMN.items():
                if q.startswith("bright_fp@recall"):
                    continue
                value = float(run["values"][fit_name(system, seed), k, end][0, i])
                rows.append({"system": system, "seed": int(seed), "scope": k, "radius_px": RADII[end], "point": "50",
                             "group": q.split("@")[0], "value": value, "supported": bool(np.isfinite(value))})
    saved = saved[(saved["radius_px"] == 2.0) | saved["group"].isin(["all", "weak", "pair_primary"])]
    check("points", rows, saved, ["system", "seed", "scope", "radius_px", "group"])
    return out


def decision_problems(s: Study, systems: Mapping[str, int], run: Mapping[str, Any], decisions: Mapping[str, Any]
                      ) -> list[str]:
    """Differences in the primary effects, guardrails, intervals, verdicts, the selection and the effects of the flow.

    .. code-block:: python

        decision_problems(s, dict(results), run, read_json(path))        # []
    """
    out, words, contrasts = [], {}, []
    checks = read_json(s.first.layout.fcunet / "acceptance.json")["checks"]
    # Every check of the released model and its input must hold; those of the port only decide the device.
    contract = all(v["passed"] for k, v in checks.items() if k not in PORT) and \
        not read_json(s.layout.stages / "fcunet-planes.json")["record"]["probe_problems"]

    def compare(what: str, e: Mapping[str, Any], old: Mapping[str, Any]) -> None:
        for k in ("delta", "low", "high", "valid", "draws"):
            if not np.isclose(e[k], old[k], rtol=0, atol=1e-8, equal_nan=True):
                out.append(f"{what}: {k} is {e[k]} instead of {old[k]}")

    for text in decisions["comparisons"]:
        new, reference = text.split(" - ")
        if new in systems and reference in systems:
            contrasts.append(text)
        else:
            words[text] = "unresolved"
    primary = {c: interval(paired(run, s.seeds, *c.split(" - "), "all@50")) for c in contrasts}
    sound = [c for c in contrasts if contract or "fcunet" not in c]
    if s.mode == "confirm" and sound:
        arrays = [paired(run, s.seeds, *c.split(" - "), "all@50") for c in sound]
        both = int(np.isfinite(np.array([np.mean(a, axis=0)[1:] for a in arrays])).all(axis=0).sum())
        for c, (low, high) in zip(sound, joint_intervals(arrays), strict=True):
            primary[c] |= {"low": low, "high": high, "valid": both}
    for c in contrasts:
        guards = {g: interval(paired(run, s.seeds, *c.split(" - "), f"{g}@50"))
                  for g in ("visible", "bright_ref", "bright_fp")}
        words[c] = word(primary[c], *guards.values(), s.cfg["rules"]) if c in sound else "unresolved"
        published = decisions["comparisons"][c]
        for e, old in ((primary[c], published["primary"]), *((guards[g], published["guards"][g]) for g in guards)):
            compare(c, e, old)
        if c == f"{decisions['selected']} - fcunet" and words[c] != "unresolved":
            back = word(negated(primary[c]), *(negated(g) for g in guards.values()), s.cfg["rules"])
            if back != decisions["selected_against_fcunet"]["backward"]["verdict"]:
                out.append(f"{c}: {back} in the other direction")
    for system, shown in decisions["flow"].items():
        for q, old in shown.items():
            if q in COLUMN:
                compare(f"{system} after - before the flow, {q}", interval(
                    paired(run, s.seeds, system, RAW[system], q)), old)
    out += [f"{c}: {w} instead of {decisions['comparisons'][c]['verdict']}" for c, w in words.items()
            if w != decisions["comparisons"][c]["verdict"]]
    if s.mode == "compare" and choice(words) != decisions["selected"]:
        out.append(f"selection: {choice(words)} instead of {decisions['selected']}")
    return out


def brightness_problems(s: Study, results: Sequence[tuple[str, int]], frames: int = 12) -> list[str]:
    """Compare saved intensities with 3 x 3 means taken directly from the raw measured planes of a few frames.

    .. code-block:: python

        brightness_problems(s, results)        # []
    """
    raw = np.load(s.layout.fcunet / "meas.npy", mmap_mode="r")
    out, chosen = [], np.unique(np.linspace(0, len(raw) - 1, frames).astype(int))
    tables = [("sites", s.layout.references / "primary_sites.parquet", "row", "col", "measured_I")]
    tables += [(fit_name(*r), s.layout.matches / f"{fit_name(*r)}_primary.parquet", "anchor_row", "anchor_col", "I")
               for r in results]
    for name, path, row, col, value in tables:
        worst = 0.0
        for i in chosen:
            t = R.read_range(path, int(i), int(i) + 1)
            t = t[np.isfinite(t[value].to_numpy(np.float64))]
            plane = np.asarray(raw[i], np.float64)
            r, c = (np.floor(t[k].to_numpy(np.float64) + 0.5).astype(int) for k in (row, col))
            mean = np.array([plane[a - 1:a + 2, b - 1:b + 2].mean() for a, b in zip(r, c, strict=True)])
            if len(t):
                worst = max(worst, float(np.abs(mean - t[value].to_numpy(np.float64)).max() / plane.max()))
        if worst > 1e-5:
            out.append(f"{name}: a saved intensity differs from the raw plane by {worst:.1e} of its maximum")
    return out


def verify_run(s: Study, results: Sequence[tuple[str, int]], workers: int) -> dict[str, Any]:
    """Recount the run, the raw list of every learned system included, and fail on any difference.

    Raises
    ------
    RuntimeError
        With the list of differences, which is also written to ``recount.json``.

    .. code-block:: python

        verify_run(s, results, 128)
    """
    done = receipt(s, "recount")
    if done is not None:
        return done["record"]
    choices = receipt(s.first, "choices")["record"]
    lists = [*results, *((RAW[k], seed) for k, seed in results if k in RAW)]
    run = replay_run(s, lists, choices, workers)
    problems = problems_of(s, lists, run, choices) + brightness_problems(s, lists)
    record = {"problems": problems, "lists": [fit_name(*r) for r in lists], "tolerance": TOLERANCE,
              "quantities": [*COLUMN, "ap", "irap"], "rows": int(s.cfg["evaluation"]["bootstrap"]["draws"]) + 1,
              "tables": [*RT.KEYS, "scorecard", "flow_scorecard", "effects", "points"]}
    write_json(s.layout.root / "recount.json", record)
    if problems:
        raise RuntimeError(f"the recount disagrees in {len(problems)} places: " + "; ".join(problems[:8]))
    write_receipt(s, "recount", "recount", [s.layout.root / "recount.json"], record, after=["decisions", "draws"])
    return record


__all__ = ["PUBLISHED", "QUANTITIES", "RADII", "areas", "best_cutoff", "brightness_problems", "choice", "interval",
           "joint_intervals", "negated", "paired", "problems_of", "read_list", "refined_again", "replay_run",
           "strength_curve", "summary_problems", "values_of", "verify_run", "word"]
