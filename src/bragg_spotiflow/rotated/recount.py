"""Independent recount of a finished run from its saved lists and references, on the CPU.

Matching, matched rates, resamples and intervals come from :mod:`~bragg_spotiflow.round7.reference`, a second
implementation that shares no code with the scoring. Strength, AP, IR-AP, cutoffs, simultaneous intervals and the
decision rules are written here a second time. Any difference raises, so nothing is frozen or reported.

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
from bragg_spotiflow.rotated.settings import KINDS, Study, receipt, write_receipt
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7.settings import fit_name

COUNTED = ("all", "weak", "visible", "bright_ref", "bright_fp")
QUANTITIES = (*(f"{k}@50" for k in COUNTED), "strength@50", "bright_fp@recall")
TOLERANCE = 1e-9
ROWS = 48                                                       # bootstrap rows per task
PORT = ("port_relative_l2", "repeat_distance_ratio", "spread_ratio", "map_mean_z", "map_max_z", "peak_ap_difference")


# ---------------------------------------------------------------------------------------------------------------------
# One list in one view
# ---------------------------------------------------------------------------------------------------------------------


def _match_task(job: tuple[Path, str, int, int, int, Path]) -> int:
    """Match some frames again, save their rankings, and count outcomes that differ from the saved events."""
    root, system, seed, first, last, out = job
    data = R.read_sites(root, first, last)
    frames = data["frames"]
    strength = R.read_range(root / "references" / "primary_sites.parquet", first, last)["I_G"].to_numpy(np.float64)
    chosen = np.arange(first, min(last, len(frames)))
    own = R.read_fit(root, system, seed, first, last)
    matched, pairs = R.match_all(own, data, 2.0, chosen), R.close_pairs(data, 2.5, 4.0)
    mask = np.zeros(len(frames), bool)
    mask[chosen] = True
    kind, status = frames["kind"].to_numpy()[matched["frame"].to_numpy()], matched["status"].to_numpy()
    site = matched["site"].to_numpy()
    share = strength / np.maximum(np.bincount(data["sites"]["frame"], weights=strength, minlength=len(frames)),
                                  1e-300)[data["sites"]["frame"].to_numpy()]
    for k in KINDS:
        r = R.replay(own, matched, data, pairs, k, 2.0, mask)
        counted = (status != R.IGNORED) & (kind == k)
        gain = np.where(status[counted] == R.TRUE, share[site[counted]] if len(share) else 0.0, 0.0)
        order = np.argsort(-own["score"].to_numpy(np.float64)[matched["detection"].to_numpy()[counted]],
                           kind="stable")
        np.savez(out / f"{k}-{first:06d}.npz", score=r.score, family=r.family, frames=r.frames, strength=gain[order],
                 **{f"gain_{g}": v for g, v in r.gains.items()}, **{f"total_{g}": v for g, v in r.totals.items()})
    saved = R.read_range(root / "matches" / f"{system}-s{seed}_primary.parquet", first, last)
    both = matched.assign(number=own["site"].to_numpy()[matched["detection"].to_numpy()]).merge(
        saved[["frame", "site", "status"]].rename(columns={"site": "number", "status": "old"}),
        on=["frame", "number"], how="outer")
    return int((both["status"] != both["old"]).sum())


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


def _value_task(job: tuple[Path, Path, str, np.ndarray, float]) -> np.ndarray:
    """:data:`QUANTITIES` of one list and view for some bootstrap rows."""
    root, folder, kind, rows, target = job
    key = f"{folder}/{kind}"
    if key not in _RANKING:
        _RANKING.clear()                                        # one ranking at a time keeps the memory small
        _RANKING[key] = *_load(folder, kind), positive_frames(root, kind)
    r, strength, positive = _RANKING[key]
    out = []
    for m in rows:
        false = R.prefix_counts(r, "fp", m[r.family])
        out.append([*R.values(r, m, COUNTED, budget=50.0),
                    R.at_budget(false, float(m @ r.frames), strength_curve(r, strength, m, positive), 50.0),
                    *(R.values(r, m, ["bright_fp"], target=target) if math.isfinite(target) else [math.nan])])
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


def replay_run(s: Study, results: Sequence[tuple[str, int]], targets: Mapping[str, float], workers: int
               ) -> dict[str, Any]:
    """Recount every list: values over the bootstrap rows, areas, cutoffs and differing outcomes.

    .. code-block:: python

        replay_run(s, results, targets, 128)["values"]["ordinary-s0", "Z"].shape        # (2001, 7)
    """
    root, work = s.layout.root, s.layout.root / "recount"
    frames = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["family"])
    families, n = int(frames["family"].max()) + 1, len(frames)
    b = s.cfg["evaluation"]["bootstrap"]
    m = R.bootstrap_rows(families, int(b["draws"]), int(b["seed"]))[:1 + int(b["draws"])]
    cuts = np.unique(np.linspace(0, n, min(n, 64) + 1).astype(int)).tolist()
    names = [fit_name(*r) for r in results]
    shutil.rmtree(work, ignore_errors=True)
    try:
        with ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
            for name in names:
                (work / name).mkdir(parents=True)
            different = sum(pool.map(_match_task, [(root, *r, a, z, work / fit_name(*r)) for r in results
                                                   for a, z in itertools.pairwise(cuts)]))
            keys = [(name, k) for name in names for k in KINDS]
            tasks = [(root, work / name, k, m[i:i + ROWS], targets[k]) for name, k in keys
                     for i in range(0, len(m), ROWS)]
            done = list(pool.map(_value_task, tasks))
            single = dict(zip(keys, pool.map(_single_task, [(root, work / name, k, m[[0, 1, len(m) // 2, -1]])
                                                            for name, k in keys]), strict=True))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    step = math.ceil(len(m) / ROWS)
    return {"values": {key: np.concatenate(done[i * step:(i + 1) * step]) for i, key in enumerate(keys)},
            "single": single, "different": different}


def _single_task(job: tuple[Path, Path, str, np.ndarray]) -> dict[str, Any]:
    root, folder, kind, rows = job
    (r, strength), positive = _load(folder, kind), positive_frames(root, kind)
    return {"areas": [areas(r, strength, m, positive) for m in rows], "cutoff": best_cutoff(r, 50.0)}


def problems_of(s: Study, results: Sequence[tuple[str, int]], run: Mapping[str, Any], choices: Mapping[str, Any]
                ) -> list[str]:
    """Differences between the recount and the published draws, areas, cutoffs, effects and decisions.

    .. code-block:: python

        problems_of(s, results, replay_run(s, results, targets, 64), choices)        # []
    """
    out = [f"{run['different']} detections have another outcome"] if run["different"] else []
    folder, decisions = s.layout.scored, read_json(s.layout.root / "decisions.json")
    counts = pd.read_parquet(folder / "counts.parquet").set_index(["system", "seed", "scope"])

    def differ(have: Any, want: Any) -> bool:
        return not np.allclose(np.asarray(have, float), np.asarray(want, float), rtol=0, atol=TOLERANCE,
                               equal_nan=True)

    for system, seed in results:
        name = fit_name(system, seed)
        with np.load(folder / "draws" / f"{name}_primary.npz") as z:
            for k in KINDS:
                for i, q in enumerate(QUANTITIES):
                    if f"{q}|{k}" not in z.files:
                        if np.isfinite(run["values"][name, k][:, i]).any():
                            out.append(f"{name} {k}: {q} was not published")
                    elif differ(run["values"][name, k][:, i], z[f"{q}|{k}"]):
                        out.append(f"{name} {k}: {q} differs")
                rows = [0, 1, len(z[f"ap|{k}"]) // 2, -1]
                for i, q in enumerate(("ap", "irap")):
                    if differ([a[i] for a in run["single"][name, k]["areas"]], z[f"{q}|{k}"][rows]):
                        out.append(f"{name} {k}: {q} differs")
        for k in KINDS if s.mode == "compare" else ():
            best, own = run["single"][name, k]["cutoff"], counts.loc[(system, seed, k)]
            if best["cutoff"] != choices["cutoffs"][name][k] or (best["tp"], best["fp"]) != (own["tp"], own["fp"]):
                out.append(f"{name} {k}: another cutoff or other counts")
    if s.mode == "compare":
        for k in KINDS:
            low = np.min([run["values"][fit_name("spotiflow", x), k][0, 0] for x in s.seeds])
            if differ(low, choices["targets"][k]):
                out.append(f"another recall target for {k}")
    return out + decision_problems(s, dict(results), run, decisions)


def decision_problems(s: Study, systems: Mapping[str, int], run: Mapping[str, Any], decisions: Mapping[str, Any]
                      ) -> list[str]:
    """Differences in the primary effects, guardrails, intervals, verdicts and the selection.

    .. code-block:: python

        decision_problems(s, dict(results), run, read_json(path))        # []
    """
    out, words, contrasts = [], {}, []
    checks = read_json(s.first.layout.fcunet / "acceptance.json")["checks"]
    # Every check of the released model and its input must hold; those of the port only decide the device.
    contract = all(v["passed"] for k, v in checks.items() if k not in PORT)

    def paired(new: str, reference: str, q: str) -> list[np.ndarray]:
        i = QUANTITIES.index(q)
        side = [[np.mean([run["values"][fit_name(x, k if x != "fcunet" else 0), v][:, i] for v in KINDS], axis=0)
                 for k in s.seeds] for x in (new, reference)]
        return [a - b for a, b in zip(*side, strict=True)]

    for text in decisions["comparisons"]:
        new, reference = text.split(" - ")
        if new in systems and reference in systems:
            contrasts.append(text)
        else:
            words[text] = "unresolved"
    primary = {c: interval(paired(*c.split(" - "), "all@50")) for c in contrasts}
    if s.mode == "confirm" and contrasts:
        arrays = [paired(*c.split(" - "), "all@50") for c in contrasts]
        both = int(np.isfinite(np.array([np.mean(a, axis=0)[1:] for a in arrays])).all(axis=0).sum())
        for c, (low, high) in zip(contrasts, joint_intervals(arrays), strict=True):
            primary[c] |= {"low": low, "high": high, "valid": both}
    for c in contrasts:
        guards = {g: interval(paired(*c.split(" - "), f"{g}@50")) for g in ("visible", "bright_ref", "bright_fp")}
        words[c] = word(primary[c], *guards.values(), s.cfg["rules"]) if contract or "fcunet" not in c else "unresolved"
        published = decisions["comparisons"][c]
        for e, old in ((primary[c], published["primary"]), *((guards[g], published["guards"][g]) for g in guards)):
            for k in ("delta", "low", "high"):
                if not np.isclose(e[k], old[k], rtol=0, atol=1e-8, equal_nan=True):
                    out.append(f"{c}: {k} is {e[k]} instead of {old[k]}")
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
    """Recount the run and fail on any difference.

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
    run = replay_run(s, results, choices["targets"], workers)
    problems = problems_of(s, results, run, choices) + brightness_problems(s, results)
    record = {"problems": problems, "lists": [fit_name(*r) for r in results], "tolerance": TOLERANCE,
              "quantities": [*QUANTITIES, "ap", "irap"], "rows": int(s.cfg["evaluation"]["bootstrap"]["draws"]) + 1}
    write_json(s.layout.root / "recount.json", record)
    if problems:
        raise RuntimeError(f"the recount disagrees in {len(problems)} places: " + "; ".join(problems[:8]))
    write_receipt(s, "recount", "recount", [s.layout.root / "recount.json"], record, after=["decisions", "draws"])
    return record


__all__ = ["QUANTITIES", "areas", "best_cutoff", "brightness_problems", "choice", "interval", "joint_intervals",
           "problems_of", "replay_run", "strength_curve", "verify_run", "word"]
