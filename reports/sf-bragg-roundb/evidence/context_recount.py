"""Recount of the `context` stage from its saved proposals, without the scorer that produced the published numbers.

Matching, ranked points, bootstrap and decision rule come from `round7/reference.py`, a second implementation that
shares no code with the evaluation. The distinct coverage is counted here with SciPy. Measured intensities, which only
decide what counts as a bright error, are taken from the saved matches. Nothing is written to the runs folder.
Takes about 4 minutes with 16 processes.

    PYTHONPATH=src python reports/sf-bragg-roundb/evidence/context_recount.py <empty work folder> 16
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from bragg_spotiflow.round7 import reference as R

RUNS = Path(__file__).resolve().parents[4] / "20_spotiflow_runs"
A, B = RUNS / "sf-bragg-round7", RUNS / "sf-bragg-roundb-mixed"
ARMS, SEEDS, KINDS, FRAMES, FAMILIES = ("Mixed", "conv", "attention"), (0, 1), ("U", "Z", "F"), 8325, 37
DRAWN, POINT = ("weak", "visible", "bright_ref"), ("all", "bright_fp")
KEPT_FP = 150                                          # per frame; the rest of a list cannot change a value at 50
RULES = {"weak_gain": 0.03, "safeguard": 0.01}
COMPARISONS = (("attention", "conv"), ("attention", "Mixed"), ("conv", "Mixed"))
NO_PAIRS = pd.DataFrame({k: np.empty(0, int) for k in ("frame", "a", "b")} | {"separation": np.empty(0)})


def link(work: Path) -> None:
    """Show the reference reader one folder with the tables of both rounds."""
    for name in ("references", "calibration"):
        (work / name).symlink_to(A / name)
    for folder in ("proposals", "matches"):
        (work / folder).mkdir()
        for arm, seed in itertools.product(ARMS, SEEDS):
            name = f"{arm}-s{seed}_primary.parquet"
            (work / folder / name).symlink_to((A if arm == "Mixed" else B) / folder / name)


def match_part(job: tuple[Path, str, int, int, int]) -> tuple[dict[str, R.Replay], int, int]:
    """Match some frames with full lists and count the outcomes that differ from the saved ones."""
    work, arm, seed, first, last = job
    data, found = R.read_sites(work, first, last), R.read_fit(work, arm, seed, first, last)
    matched = R.match_all(found, data, 2.0, range(first, last))
    saved = R.read_range(work / "matches" / f"{arm}-s{seed}_primary.parquet", first, last)
    both = matched.assign(number=found["site"].to_numpy()[matched["detection"]]).merge(
        saved[["frame", "site", "status"]].rename(columns={"site": "number", "status": "old"}), on=["frame", "number"],
        how="outer")
    use = np.zeros(FRAMES, bool)
    use[first:last] = True
    out = {k: R.replay(found, matched, data, NO_PAIRS, k, 2.0, use) for k in KINDS}
    weak = data["sites"].assign(visible=data["sites"]["visible"] & data["sites"]["weak"])
    for k in KINDS:                                    # the same count again for weak sites above the visibility cutoff
        other = R.replay(found, matched, data | {"sites": weak}, NO_PAIRS, k, 2.0, use)
        out[k].gains["visible_weak"], out[k].totals["visible_weak"] = other.gains["visible"], other.totals["visible"]
    return out, int((both["status"] != both["old"]).sum()), len(matched)


def shorten(r: R.Replay) -> R.Replay:
    """The best detections with `KEPT_FP` false positives per frame; totals stay those of all sites."""
    end = int(np.searchsorted(np.cumsum(r.gains["fp"], dtype=np.int64), KEPT_FP * r.frames.sum()))
    return R.build(r.score[:end], r.family[:end], {k: v[:end] for k, v in r.gains.items()}, r.frames, r.totals)


def draw_part(job: tuple[Path, str, np.ndarray]) -> np.ndarray:
    """Recalls at 50 false positives per frame for some bootstrap rows."""
    path, key, rows = job
    r = pd.read_pickle(path / f"{key}.pkl")
    return np.array([R.values(r, m, DRAWN, budget=50.0) for m in rows])


def coverage_part(job: tuple[Path, int, int, int]) -> np.ndarray:
    """Weak sites with a candidate of their own when both lists of a comparison are cut to the shorter length."""
    work, seed, first, last = job
    data = R.read_sites(work, first, last)
    lists, weak = {a: R.read_fit(work, a, seed, first, last) for a in ARMS}, data["sites"][data["sites"]["weak"]]
    out = np.zeros((last - first, len(COMPARISONS), 2), int)
    for i, frame in enumerate(range(first, last)):
        sites = weak.loc[weak["frame"] == frame, ["row", "col"]].to_numpy()
        own = {a: t.loc[t["frame"] == frame, ["row", "col"]].to_numpy(np.float64) for a, t in lists.items()}
        for c, pair in enumerate(COMPARISONS):
            k = min(len(own[a]) for a in pair)
            for side, a in enumerate(pair):
                near = cKDTree(sites).query_ball_point(own[a][:k], 2.0) if len(sites) and k else []
                n = [len(x) for x in near]
                graph = csr_matrix((np.ones(sum(n)), np.concatenate(near).astype(int) if sum(n) else [],
                                    np.r_[0, np.cumsum(n)]), shape=(len(n), len(sites))) if sum(n) else None
                out[i, c, side] = 0 if graph is None else (maximum_bipartite_matching(graph) >= 0).sum()
    return out


def main(work: Path, workers: int) -> None:
    """Print every recounted number beside the published one."""
    link(work)
    cuts = np.linspace(0, FRAMES, 49).astype(int)
    pieces, fits = list(itertools.pairwise(cuts.tolist())), list(itertools.product(ARMS, SEEDS))
    m = R.bootstrap_rows(FAMILIES, 2000, 0)
    published = json.loads((B / "decisions" / "context.json").read_text())
    effects = pd.read_parquet(B / "decisions" / "context_effects.parquet")
    effects = effects[effects["measure"] == "difference"].set_index(["new", "reference", "quantity", "scope"])
    targets, worst, problems = published["recall_targets"]["values"], 0.0, []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(work, a, k, x, y) for a, k in fits for x, y in pieces]
        parts, point, keys = list(pool.map(match_part, jobs)), {}, []
        print(f"{sum(p[2] for p in parts)} detections matched again, {sum(p[1] for p in parts)} with another outcome")
        for i, (a, s) in enumerate(fits):
            for k in KINDS:
                r = shorten(R.join([p[0][k] for p in parts[i * len(pieces):(i + 1) * len(pieces)]]))
                pd.to_pickle(r, work / f"{a}-{s}-{k}.pkl")
                keys.append((a, s, k))
                one = np.ones(FAMILIES, int)
                names = (*POINT, "visible_weak")
                point[a, s, k] = dict(zip(names, R.values(r, one, names, budget=50.0), strict=True))
                point[a, s, k]["bright_fp@recall"] = R.values(r, one, ["bright_fp"], target=targets[k])[0]
        blocks = np.array_split(m, 8)
        drawn = list(pool.map(draw_part, [(work, "-".join(map(str, key)), b) for key in keys for b in blocks]))
        value = {key: np.concatenate(drawn[i * 8:(i + 1) * 8]) for i, key in enumerate(keys)}
        cover = {s: np.concatenate(list(pool.map(coverage_part, [(work, s, x, y) for x, y in pieces]))) for s in SEEDS}
    frames = R.read_sites(work)
    kind, sites = frames["frames"]["kind"].to_numpy(), frames["sites"]
    weak = np.bincount(sites["frame"], sites["weak"], FRAMES)

    def compare(label: str, have: float, want: float) -> None:
        nonlocal worst
        worst = max(worst, abs(have - want)) if np.isfinite([have, want]).all() else np.inf
        if not abs(have - want) < 1e-9:
            problems.append(f"{label}: {have} instead of {want}")

    print("\nnew against old | quantity | scope | recounted effect, 95 % interval, seeds (points)")
    for c, (new, old) in enumerate(COMPARISONS):
        name, kept = "reference" if old == "Mixed" else old, {}
        for q, (scope, members) in itertools.product(range(3), {"U": "U", "Z": "Z", "F": "F", "ZF": "ZF"}.items()):
            gain = [np.mean([value[new, s, k][:, q] - value[old, s, k][:, q] for k in members], axis=0) for s in SEEDS]
            e, row = R.summarize(gain, FAMILIES), effects.loc[(new, name, f"{DRAWN[q]}@50", scope)]
            for k in ("delta", "low", "high"):
                compare(f"{new}-{old} {DRAWN[q]} {scope} {k}", e[k], row[k])
            for s in SEEDS:
                compare(f"{new}-{old} {DRAWN[q]} {scope} seed {s}", e["seeds"][s], row[f"effect_seed{s}"])
            kept[DRAWN[q], scope] = e
            print(f"{new} against {old} | {DRAWN[q]} | {scope} | {100 * e['delta']:+.2f} [{100 * e['low']:+.2f}, "
                  f"{100 * e['high']:+.2f}] " + " ".join(f"{100 * x:+.2f}" for x in e["seeds"]))
        guards = [kept["visible", "ZF"], kept["bright_ref", "ZF"]]
        action = R.verdict(kept["weak", "ZF"], guards, [], RULES | {"u_drop": 1.0}, FAMILIES)
        saved = published["comparisons"][c]
        if (saved["new"], saved["compared_with"], saved["recommendation"]["action"]) != (new, name, action):
            problems.append(f"{new} against {old}: {action}")
        share = [np.mean([(cover[s][kind == k, c, 0] - cover[s][kind == k, c, 1]).sum() / weak[kind == k].sum()
                          for k in "ZF"]) for s in SEEDS]
        for s in SEEDS:
            compare(f"{new}-{old} coverage seed {s}", share[s], saved["distinct_coverage"]["seeds"][s])
        print(f"{new} against {old} | distinct coverage | ZF | {100 * np.mean(share):+.2f}; decision: {action}")
    for row in published["operating_points"]:
        arm = "Mixed" if row["arm"] == "reference" else row["arm"]
        for s in SEEDS:
            for q, own in (("all@50", "all"), ("bright_fp@50", "bright_fp"), ("visible_weak@50", "visible_weak"),
                           ("bright_fp@recall", "bright_fp@recall")):
                have = np.mean([point[arm, s, k][own] for k in row["scope"]])
                compare(f"{arm}-s{s} {q} {row['scope']}", have, row[q][s])
    print(f"\nlargest difference to a published number: {worst:.1e}; problems: {problems or 'none'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
