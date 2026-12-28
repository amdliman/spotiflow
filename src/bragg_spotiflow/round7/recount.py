"""Recount of a finished run from its saved tables, on the CPU, without a network and without the evaluation code.

``verify_run`` repeats the published comparison with :mod:`~bragg_spotiflow.round7.reference`: it matches the saved
proposals again, enumerates every whole-score prefix for every bootstrap row, classifies every site again, applies the
declared rule and compares everything with the published numbers. ``recount`` does the same at another tolerance or
budget, as new tables.

.. code-block:: bash

    python -m bragg_spotiflow.round7 run recount --radius 1.5 --budget 25
"""

from __future__ import annotations

import json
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
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7.settings import KINDS, Settings, fit_name, main_fits, receipt, write_receipt

AT_BUDGET = ("weak", "visible", "bright_ref", "all", "pair")
AT_RECALL = ("bright_fp",)
PUBLISHED = {"weak": "weak@50", "visible": "visible@50", "bright_ref": "bright_ref@50", "all": "all@50",
             "pair": "pair_primary@50", "bright_fp": "bright_fp@recall"}
TOLERANCE = 1e-9
ROWS = 32                                              # bootstrap rows per task


def _match_task(job: tuple[Path, str, int, float, int, int, Path, bool]) -> dict[str, Any]:
    """Match some frames again; keeps the rankings on disk and compares the outcome with the saved events."""
    root, arm, seed, radius, first, last, out, compare = job
    found, matched, reached = R.replays(root, arm, seed, radius, first, last)
    np.savez(out / f"reach-{first}.npz", **{k: reached[k].to_numpy() for k in reached})
    for kind, r in found.items():
        np.savez(out / f"{kind}-{first}.npz", score=r.score, family=r.family, frames=r.frames,
                 **{f"gain_{k}": v for k, v in r.gains.items()}, **{f"total_{k}": v for k, v in r.totals.items()})
    different = 0
    if compare:
        suffix = "" if radius == 2.0 else f"_{radius:g}px"
        saved = R.read_range(root / "matches" / f"{arm}-s{seed}_primary{suffix}.parquet", first, last)
        both = matched.merge(saved[["frame", "site", "status"]].rename(columns={"site": "number", "status": "old"}),
                             on=["frame", "number"], how="outer")
        different = int((both["status"] != both["old"]).sum())
    return {"detections": len(matched), "different": different}


def _load_ranking(folder: Path, kind: str) -> R.Replay:
    parts = []
    for path in sorted(folder.glob(f"{kind}-*.npz")):
        with np.load(path) as z:
            parts.append(R.Replay(z["score"], z["family"], {k[5:]: z[k] for k in z.files if k.startswith("gain_")},
                                  np.empty(0, int), z["frames"], {k[6:]: z[k] for k in z.files
                                                                  if k.startswith("total_")}))
    return R.join(parts)


def _load_reach(folder: Path, firsts: Sequence[int]) -> pd.DataFrame:
    parts = []
    for first in firsts:
        with np.load(folder / f"reach-{first}.npz") as z:
            parts.append(pd.DataFrame({k: z[k] for k in z.files}))
    return pd.concat(parts, ignore_index=True)


_RANKING: dict[tuple[str, str], R.Replay] = {}


def _value_task(job: tuple[Path, str, np.ndarray, float, float]) -> np.ndarray:
    """All quantities of one fit and kind for some bootstrap rows; the ranking is opened once per process."""
    folder, kind, rows, budget, target = job
    key = str(folder), kind
    if key not in _RANKING:
        _RANKING.clear()                               # one ranking at a time keeps the memory small
        _RANKING[key] = _load_ranking(folder, kind)
    r = _RANKING[key]
    return np.array([[*R.values(r, m, AT_BUDGET, budget=budget),
                      *(R.values(r, m, AT_RECALL, target=target) if math.isfinite(target) else [math.nan])]
                     for m in rows])


def replay_run(s: Settings, workers: int, radius: float, budget: float, draws: int, compare: bool = False
               ) -> dict[str, Any]:
    """Values of every main fit, kind and quantity over the bootstrap rows, from the saved proposals and references.

    .. code-block:: python

        replay_run(s, 60, 2.0, 50.0, 2000)["values"]["Mixed-s0", "Z"].shape
    """
    root, work = s.layout.root, s.layout.root / "recount" / f"rankings-{radius:g}px"
    frames = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["family"])
    families, n = int(frames["family"].max()) + 1, len(frames)
    m = R.bootstrap_rows(families, draws, int(s.r5["evaluation"]["bootstrap"]["seed"]))
    cuts = np.unique(np.linspace(0, n, min(n, 4 * workers) + 1).astype(int))
    pieces, fits = list(zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True)), main_fits(s)
    shutil.rmtree(work, ignore_errors=True)
    try:
        with ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = []
            for arm, seed in fits:
                (work / fit_name(arm, seed)).mkdir(parents=True)
                jobs += [(root, arm, seed, radius, a, b, work / fit_name(arm, seed), compare) for a, b in pieces]
            matched = list(pool.map(_match_task, jobs))
            # The recall targets are read off again from the unweighted Original rankings.
            one = np.ones(families, int)
            rankings = {(fit_name(a, k), x): _load_ranking(work / fit_name(a, k), x) for a, k in fits for x in KINDS}
            first = s.r7["training"]["arms"][0]
            targets = {x: min(R.values(rankings[fit_name(first, k), x], one, ["all"], budget=budget)[0]
                              for k in s.r7["training"]["seeds"]) for x in KINDS}
            names = [fit_name(a, k) for a, k in fits]
            cutoffs = {f: cutoff_at([rankings[f, x] for x in KINDS], budget) for f in names}
            prefix = {f: {x: cutoff_at([rankings[f, x]], budget) for x in KINDS} for f in names}
            reached = {f: _load_reach(work / f, [a for a, _ in pieces]) for f in names}
            tasks = [(work / f, x, m[i:i + ROWS], budget, targets[x]) for f, x in rankings
                     for i in range(0, len(m), ROWS)]
            done = list(pool.map(_value_task, tasks))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    step = math.ceil(len(m) / ROWS)
    found = {key: np.concatenate(done[i * step:(i + 1) * step]) for i, key in enumerate(rankings)}
    return {"values": found, "families": families, "targets": targets, "cutoffs": cutoffs, "prefix_cutoffs": prefix,
            "reach": reached, "multiplicities": m, "detections": sum(r["detections"] for r in matched),
            "different": sum(r["different"] for r in matched)}


def cutoff_at(rankings: Sequence[R.Replay], budget: float) -> float:
    """Lowest score of the longest list over these kinds of view with at most ``budget`` false positives per frame.

    .. code-block:: python

        cutoff_at([u, z, f], 50.0)        # the pooled cutoff
    """
    r = R.join(rankings)
    false = R.prefix_counts(r, "fp", np.ones(len(r.score), int))
    k = int(np.flatnonzero(false <= budget * r.frames.sum())[-1])
    return float(r.score[r.ends[k - 1]]) if k else math.inf


def effects_of(s: Settings, run: Mapping[str, Any]) -> pd.DataFrame:
    """Mixed minus Original for every quantity on U, Z, F and the zone and free mean, with the family interval.

    .. code-block:: python

        effects_of(s, replay_run(s, 60, 2.0, 50.0, 2000)).query("scope == 'ZF' and quantity == 'weak'")
    """
    reference, new = s.r7["training"]["arms"]
    rows, seeds = [], s.r7["training"]["seeds"]
    for i, name in enumerate((*AT_BUDGET, *AT_RECALL)):
        for scope, members in {**{k: (k,) for k in KINDS}, "ZF": ("Z", "F")}.items():
            pick = {(a, k): np.stack([run["values"][fit_name(a, k), x][:, i] for x in members])
                    for a in (reference, new) for k in seeds}
            kinds = {"difference": lambda a, b: a - b}
            if name in AT_RECALL:
                kinds["reduction"] = lambda a, b: np.where(b > 0, 1 - a / np.where(b > 0, b, 1), np.nan)
            for measure, compare in kinds.items():
                per_seed = [compare(pick[new, k], pick[reference, k]).mean(axis=0) for k in seeds]
                e = R.summarize(per_seed, run["families"])
                rows.append({"quantity": name, "scope": scope, "measure": measure,
                             **{f"reference_seed{k}": float(pick[reference, k][:, 0].mean()) for k in seeds},
                             **{f"new_seed{k}": float(pick[new, k][:, 0].mean()) for k in seeds},
                             **{f"effect_seed{k}": v for k, v in zip(seeds, e["seeds"], strict=True)},
                             **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}})
    return pd.DataFrame(rows)


def site_outcomes(s: Settings, run: Mapping[str, Any], name: str) -> dict[str, np.ndarray]:
    """Outcome of every site of a fit at the cutoff of its own kind of view and at the pooled cutoff.

    .. code-block:: python

        site_outcomes(s, run, "Mixed-s0")["prefix"]        # indices into reference.OUTCOMES
    """
    folder = s.layout.root / "references"
    kind = pd.read_parquet(folder / "primary_frames.parquet", columns=["kind"])["kind"].to_numpy()
    own = kind[pd.read_parquet(folder / "primary_sites.parquet", columns=["frame"])["frame"].to_numpy()]
    limit = np.array([run["prefix_cutoffs"][name][k] for k in KINDS])[pd.Categorical(own, KINDS).codes]
    return {"prefix": R.outcome(run["reach"][name], limit), "pooled": R.outcome(run["reach"][name],
                                                                               run["cutoffs"][name])}


def outcome_table(s: Settings, run: Mapping[str, Any]) -> pd.DataFrame:
    """Sites per outcome for every fit, kind of view, angle and group at both cutoffs.

    .. code-block:: python

        outcome_table(s, run).query("group == 'weak' and cutoff_from == 'prefix'")
    """
    data, rows = R.read_sites(s.layout.root), []
    facts = data["frames"][["kind", "alpha_mrad"]].iloc[data["sites"]["frame"]].reset_index(drop=True)
    for name in run["reach"]:
        for point, code in site_outcomes(s, run, name).items():
            t = facts.assign(sites=1, **{k: code == i for i, k in enumerate(R.OUTCOMES)})
            for group in ("all", "weak", "visible", "bright_ref"):
                rows.append(t[data["sites"][group].to_numpy(bool)].groupby(["kind", "alpha_mrad"], as_index=False).sum()
                            .assign(fit=name, cutoff_from=point, group=group))
    return pd.concat(rows, ignore_index=True)


def action_of(s: Settings, effects: pd.DataFrame, losses: Sequence[float], families: int) -> str:
    """The recommendation that follows from recounted effects; ``losses`` are the changes behind the trade-off flags.

    .. code-block:: python

        action_of(s, effects, [], 37)
    """
    seeds, t = s.r7["training"]["seeds"], effects[effects["measure"] == "difference"].set_index(["quantity", "scope"])

    def one(name: str) -> dict[str, Any]:
        r = t.loc[(name, "ZF")]
        return {**{k: float(r[k]) for k in ("delta", "low", "high", "valid", "draws")},
                "seeds": [float(r[f"effect_seed{k}"]) for k in seeds]}

    return R.verdict(one("weak"), [one("visible"), one("bright_ref")], losses, s.r7["rules"], families)


def omitted_problems(s: Settings, run: Mapping[str, Any], action: str, support: Mapping[str, Any]) -> list[str]:
    """Differences in the values and actions that remain when one family is left out.

    .. code-block:: python

        omitted_problems(s, run, "adopt", decision["support"])        # []
    """
    (reference, new), seeds, out = s.r7["training"]["arms"], s.r7["training"]["seeds"], []
    path = s.layout.scores / "omitted_families.parquet"
    saved = pd.read_parquet(path).set_index(["quantity", "scope", "family"]).sort_index()
    names = pd.read_parquet(s.layout.scores / "families.parquet")["family_id"].tolist()
    groups, numbers, changed = ("weak", "visible", "bright_ref"), ("delta", "low", "high", "valid", "draws"), []

    def gain(group: str, kinds: Sequence[str], seed: int) -> np.ndarray:
        i = AT_BUDGET.index(group)
        a, b = (np.stack([run["values"][fit_name(arm, seed), x][:, i] for x in kinds]) for arm in (new, reference))
        return (a - b).mean(axis=0)

    for f, name in enumerate(names):
        judged = {}
        for g in groups:
            for scope, kinds in {**{k: (k,) for k in KINDS}, "ZF": ("Z", "F")}.items():
                e = R.summarize([gain(g, kinds, k) for k in seeds], run["families"], (f, run["multiplicities"]))
                old, judged[g, scope] = saved.loc[(f"{g}@50", scope, f)], e
                have = np.array([*(e[k] for k in numbers), *e["seeds"]], float)
                want = old[[*numbers, *(f"effect_seed{k}" for k in seeds)]].to_numpy(float)
                if not np.allclose(have, want, rtol=0, atol=TOLERANCE, equal_nan=True):
                    out.append(f"{g} {scope} without {name}: {have.tolist()} instead of {want.tolist()}")
        losses = [float(saved.loc[(f"{g}@50", x, f), "delta"]) for g in groups for x in ("U", "Z", "F", "U_4", "ZF_4")]
        other = R.verdict(judged["weak", "ZF"], [judged[g, "ZF"] for g in groups[1:]], losses, s.r7["rules"],
                          int(saved.loc[("weak@50", "ZF", f), "families"]))
        changed += [name] if other != action else []
    if changed != support["action_changes_without"]:
        out.append(f"families that decide alone: {changed} instead of {support['action_changes_without']}")
    return out


def same(a: float, b: float) -> bool:
    """Whether two published numbers agree; an undefined one agrees only with another undefined one.

    .. code-block:: python

        same(0.25, 0.25 + 1e-12), same(math.nan, math.nan), same(math.nan, 0.25)        # (True, True, False)
    """
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= TOLERANCE * max(1.0, abs(b))


def compare_published(s: Settings, run: Mapping[str, Any], effects: pd.DataFrame) -> list[str]:
    """Differences between the recount and the published cutoffs, targets, effects, site outcomes and decision.

    .. code-block:: python

        compare_published(s, run, effects_of(s, run))        # []
    """
    out, seal = [], read_json(s.layout.scores / "seal.json")
    if run["different"]:
        out.append(f"{run['different']} detections have another outcome")
    for k, v in run["targets"].items():
        if not same(v, float(seal["recall_targets"][k])):
            out.append(f"recall target of {k}: {v} instead of {seal['recall_targets'][k]}")
    for k, v in run["cutoffs"].items():
        if v != seal["cutoffs"][k]["pooled"]:
            out.append(f"cutoff of {k}: {v} instead of {seal['cutoffs'][k]['pooled']}")
    saved = pd.read_parquet(s.layout.scores / "effects.parquet").set_index(["quantity", "scope", "measure"])
    numbers = [c for c in effects if c not in ("quantity", "scope", "measure")]
    for r in effects.to_dict("records"):
        key = PUBLISHED[r["quantity"]], r["scope"], r["measure"]
        if key not in saved.index:                         # nothing is published at a recall that is never reached
            out += [f"{' '.join(key)} is missing: {r['delta']}"] if math.isfinite(r["delta"]) else []
            continue
        out += [f"{r['quantity']} {r['scope']} {r['measure']} {c}: {r[c]} instead of {saved.loc[key, c]}"
                for c in numbers if not same(float(r[c]), float(saved.loc[key, c]))]
    for name in run["reach"]:
        old = pd.read_parquet(s.layout.diagnostics / f"{name}_sites.parquet")
        for point, code in site_outcomes(s, run, name).items():
            wrong = int((code != old[f"stage_{point}"].to_numpy()).sum())
            if wrong:
                out.append(f"{name}: {wrong} sites have another outcome at the {point} cutoff")
    m = pd.read_parquet(s.layout.scores / "multiplicities.parquet").to_numpy()
    if not np.array_equal(m, run["multiplicities"]):
        out.append("the bootstrap samples differ")
    # The trade-off flags cover more groups and angles than are recounted; their published mean changes are used.
    decision = read_json(s.layout.root / "decisions.json")["primary"]
    losses = [float(saved.loc[(f"{g}@50", x, "difference"), "delta"]) for g in ("weak", "visible", "bright_ref")
              for x in ("U", "Z", "F", "U_4", "ZF_4")]
    action = action_of(s, effects, losses, decision["support"]["families"])
    if action != decision["recommendation"]["action"]:
        out.append(f"decision: {action} instead of {decision['recommendation']['action']}")
    return out + omitted_problems(s, run, action, decision["support"])


def diagnostic_problems(s: Settings) -> list[str]:
    """Counting identities between the diagnostic tables, the saved events and the sites.

    .. code-block:: python

        diagnostic_problems(s)        # []
    """
    out, root = [], s.layout.root
    sites = pd.read_parquet(root / "references" / "primary_sites.parquet", columns=["frame", "weak"])
    kind = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["kind"])["kind"].to_numpy()
    for arm, seed in main_fits(s):
        name = fit_name(arm, seed)
        cutoffs = receipt(s, f"diagnosed-{name}")["record"]["cutoffs"]
        ev = pd.read_parquet(root / "matches" / f"{name}_primary.parquet", columns=["frame", "logit", "status", "ref"])
        own = kind[ev["frame"].to_numpy()]
        stage = pd.read_parquet(s.layout.diagnostics / f"{name}_sites.parquet")
        table = pd.read_parquet(s.layout.diagnostics / f"{name}_outcomes.parquet")
        for point in ("prefix", "pooled"):
            limit = np.array([cutoffs[point].get(k, math.inf) for k in KINDS])[pd.Categorical(own, KINDS).codes]
            hit = ev[(ev["status"] == R.TRUE) & (ev["logit"].to_numpy(np.float64) >= limit)]
            found = np.zeros(len(sites), bool)
            found[hit["ref"].to_numpy()] = True
            if not np.array_equal(found, stage[f"stage_{point}"].to_numpy() == 0):
                out.append(f"{name}: found sites at the {point} cutoff differ from the events")
            for group, member in (("all", np.ones(len(sites), bool)), ("weak", sites["weak"].to_numpy(bool))):
                t = table[(table["point"] == point) & (table["group"] == group)]
                if int(t["sites"].sum()) != int(member.sum()) or int(t["found"].sum()) != int((member & found).sum()):
                    out.append(f"{name}: the {group} outcomes at the {point} cutoff do not add up")
        false = np.bincount(pd.Categorical(own, KINDS).codes[(ev["status"] == R.FALSE) & (
            ev["logit"].to_numpy(np.float64) >= np.array([cutoffs["prefix"].get(k, math.inf) for k in KINDS])[
                pd.Categorical(own, KINDS).codes])], minlength=3)
        frames = np.array([(kind == k).sum() for k in KINDS])
        if (false > float(s.r5["evaluation"]["budget"]) * frames).any():
            out.append(f"{name}: a list exceeds the budget")
    return out


def access_problems(s: Settings) -> list[str]:
    """Reads in the ledger that are not on the recorded allow-list or whose role is not open.

    .. code-block:: python

        access_problems(s)        # []
    """
    allowed = pd.read_parquet(s.layout.manifest / "allowed_scan.parquet")
    known = dict(zip(zip(allowed["root_key"], allowed["rel_path"], strict=True), allowed["role"], strict=True))
    frozen = pd.read_parquet(s.layout.manifest / "parents.parquet").set_index("parent_uuid")["role"]
    open_roles = s.r7["census"]["open_roles"]
    wrong = (allowed["parent_uuid"].map(frozen) != allowed["role"]) | ~allowed["role"].isin(open_roles)
    out = [f"allow-list: {int(wrong.sum())} stacks of closed or changed roles"] if wrong.any() else []
    for path in sorted((s.layout.accounting / "access").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if known.get((row["root"], row["path"])) != row["role"]:
                out.append(f"{row['root']}/{row['path']} was read for {row['purpose']} and is not on the list")
    return out


def verify_run(s: Settings, workers: int) -> dict[str, Any]:
    """Recount, compare with the published numbers, check access and package, and write ``checks.json``.

    .. code-block:: python

        verify_run(s, 60)["problems"]        # []
    """
    from bragg_spotiflow.round7.export import check_package, seal_package
    from bragg_spotiflow.round7.guard import access_summary

    e, checks = s.r5["evaluation"], {}
    run = replay_run(s, workers, float(e["match_radius_px"]), float(e["budget"]), int(e["bootstrap"]["draws"]), True)
    effects = effects_of(s, run)
    checks["published numbers"] = compare_published(s, run, effects)
    close = replay_run(s, workers, float(e["sensitivity_match_px"]), float(e["budget"]), 0, True)
    checks["1 px matches"] = [f"{close['different']} detections have another outcome"] if close["different"] else []
    checks["diagnostic counts"] = diagnostic_problems(s)
    checks["closed data"] = access_problems(s)
    checks["package"] = check_package(s.package)
    problems = [f"{k}: {p}" for k, v in checks.items() for p in v]
    s.layout.root.joinpath("recount").mkdir(exist_ok=True)
    path = s.layout.root / "recount" / "effects.csv"
    effects.to_csv(path, index=False)
    result = {"verified": not problems, "problems": problems, "checks": {k: len(v) for k, v in checks.items()},
              "questions": read_json(s.package / "metadata" / "questions.json"),
              "detections_matched_again": run["detections"] + close["detections"],
              "access": access_summary(s.layout.accounting / "access"),
              "independent_of": "network, training process and evaluation code: it reads proposals and references"}
    write_json(s.layout.root / "checks.json", result)
    result |= seal_package(s, result)
    write_json(s.layout.root / "checks.json", result)
    if result["verified"]:
        write_receipt(s, "verified", "export", [s.layout.root / "checks.json", path], {"zip_sha256": result[
            "zip_sha256"]})
    return result


def recount(s: Settings, workers: int, radius: float | None = None, budget: float | None = None,
            draws: int | None = None) -> pd.DataFrame:
    """Scores, effects, cutoffs, site outcomes and the action at another tolerance or budget, from the saved tables.

    The published results stay as they are; the new tables carry the settings in their names.

    .. code-block:: python

        recount(s, 8, radius=1.5, draws=0)[["quantity", "scope", "delta"]]
    """
    e = s.r5["evaluation"]
    if receipt(s, "primary") is None:
        raise RuntimeError("there is no sealed primary result to recount")
    radius, budget = float(radius or e["match_radius_px"]), float(budget or e["budget"])
    run = replay_run(s, workers, radius, budget, int(e["bootstrap"]["draws"] if draws is None else draws))
    table = effects_of(s, run).assign(radius_px=radius, fp_per_frame=budget)
    folder = s.layout.root / "recount"
    folder.mkdir(exist_ok=True)
    name = f"{radius:g}px_{budget:g}fp"
    table.to_csv(folder / f"effects_{name}.csv", index=False)
    outcome_table(s, run).to_csv(folder / f"outcomes_{name}.csv", index=False)
    write_json(folder / f"operating_points_{name}.json", {
        "pooled_cutoffs": run["cutoffs"], "prefix_cutoffs": run["prefix_cutoffs"], "recall_targets": run["targets"],
        "action": action_of(s, table, [], run["families"]) if (draws is None or draws) else "needs bootstrap draws"})
    return table


__all__ = ["action_of", "compare_published", "cutoff_at", "diagnostic_problems", "effects_of", "outcome_table",
           "recount", "replay_run", "site_outcomes", "verify_run"]
