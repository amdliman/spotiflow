"""From ranked lists to paired effects: the FCU-Net recipe, cutoffs, family resamples and the five-row scorecard.

Every learned system has two lists of the same candidates: ``ordinary`` holds the positions after the flow, which are
the deployed ones, and ``ordinary-raw`` those before it. The cutoffs come from the refined list and are used for both.
FCU-Net has one list. All nine are matched within 2, 1 and 0.5 px.

Seeds are never pooled. The zone and the free view count equally, then the two seeds. The one FCU-Net result is paired
with each learned seed. All systems, seeds, views and quantities share the same family resamples.

.. code-block:: python

    recipe = choose_recipe(s, recipe_rows(s, t, maxima, pool))
    record = score_result(s, "ordinary", 0, table, pool)["lists"]["ordinary-raw"]
    draw_all(s, results, choices, workers); effects(load_all(s, results), CONTRASTS, seeds)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.rotated import tables as T
from bragg_spotiflow.rotated.decide import BASE, FCUNET, effect
from bragg_spotiflow.rotated.positions import view
from bragg_spotiflow.rotated.settings import FITTED, KINDS, RAW, Study
from bragg_spotiflow.round5.curves import pair_groups
from bragg_spotiflow.round5.scoring import SplitTables
from bragg_spotiflow.round7 import scoring as S7
from bragg_spotiflow.round7.census import ANGLES, write_table
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.train import decode_pool

EVENTS = ["frame", "logit", "status", "ref", "dist", "bright", "brightest", "bright_C", "valid_I"]
AT_RECALL = ("fp", "undefined_fp", "bright_fp", "brightest_fp", "bright_C_fp", "weak", "visible", "visible_weak",
             "bright_ref", "strong_quarter")
FEW = ("all", "weak", "visible", "pair_primary", "pair_all")              # also at the stricter matching radii
SOURCE = {v: k for k, v in RAW.items()}                                    # system behind a raw list
PAIRED = {"ZF": KINDS} | {f"ZF_{a}": tuple(f"{k}_{a}" for k in KINDS) for a in ANGLES}


def lists_of(results: Sequence[tuple[str, int]]) -> list[tuple[str, int]]:
    """The scored lists of some results: all deployed lists, then the raw lists of the learned systems.

    .. code-block:: python

        lists_of([("ordinary", 0), ("fcunet", 0)])        # [..., ('ordinary-raw', 0)]
    """
    return [*results, *((RAW[k], seed) for k, seed in results if k in RAW)]


def radius_name(s: Study, radius: float) -> str:
    """Ending of the quantities and files of a stricter matching radius; empty for the main one.

    .. code-block:: python

        radius_name(s, 0.5), radius_name(s, 2.0)        # ('_0.5px', '')
    """
    return "" if float(radius) == float(s.cfg["evaluation"]["match_px"]) else f"_{radius:g}px"


def paths(s: Study, system: str, seed: int) -> dict[str, Path]:
    """Files of one scored list, with its events for every radius (``events``, ``events_1px``, ``events_0.5px``). The
    proposals and events have the names that the recount reads; a raw list shares the proposals of its system.

    .. code-block:: python

        paths(s, "fcunet", 0)["events"].name        # 'fcunet-s0_primary.parquet'
    """
    name = f"{fit_name(system, seed)}_primary"
    ends = [radius_name(s, r) for r in s.cfg["evaluation"]["radii_px"]]
    return {**{f"events{x}": s.layout.matches / f"{name}{x}.parquet" for x in ends},
            "sites": s.layout.matches / f"{name}_sites.parquet", "draws": s.layout.scored / "draws" / f"{name}.npz",
            "points": s.layout.scored / "draws" / f"{name}_points.parquet",
            "curves": s.layout.scored / "draws" / f"{name}_curves.parquet",
            "proposals": s.layout.proposals / f"{fit_name(SOURCE.get(system, system), seed)}_primary.parquet"}


# ---------------------------------------------------------------------------------------------------------------------
# The recipe of FCU-Net
# ---------------------------------------------------------------------------------------------------------------------


def on_validation(s: Study, what: str) -> None:
    """Refuse to choose anything on the frames of the confirmation.

    Raises
    ------
    RuntimeError
        In Run 2, which takes every choice from the frozen Run 1.

    .. code-block:: python

        on_validation(s, "a cutoff")
    """
    if s.mode != "compare":
        raise RuntimeError(f"{what} may only be chosen on the validation families of Run 1, never in the confirmation")


def recipe_rows(s: Study, t: SplitTables, maxima: pd.DataFrame, pool: Executor | None) -> pd.DataFrame:
    """The matched-rate values of all six scores and suppression radii, from the same maxima.

    .. code-block:: python

        recipe_rows(s, t, maxima, pool).query("point == '50' and group == 'all'")
    """
    on_validation(s, "the FCU-Net recipe")
    f, e, rows = s.cfg["fcunet"], s.cfg["evaluation"], []
    use = {k: v for k, v in T.scopes(t).items() if k in KINDS}
    for score in f["scores"]:
        for radius in f["radii_px"]:
            ev = T.match_list(s, t, T.recipe_table(maxima, score, radius), float(e["match_px"]), pool)
            for scope, mask in use.items():
                rows += T.ranked_rows(T.Ranked.build(s, t, ev, mask), e["fp_marks"], None, s.r7["evaluation"],
                                      score=score, radius_px=int(radius), scope=scope)
    return pd.DataFrame(rows)


def choose_recipe(s: Study, rows: pd.DataFrame) -> dict[str, Any]:
    """The recipe with the best primary score; ties go to the listed order of scores, then to the smaller radius.

    .. code-block:: python

        choose_recipe(s, rows)        # {'score': 'height', 'radius_px': 2, 'primary': 0.35, ...}
    """
    on_validation(s, "the FCU-Net recipe")
    f, point = s.cfg["fcunet"], f"{s.cfg['evaluation']['budget']:g}"
    own = rows[(rows["point"] == point) & (rows["group"] == "all")]
    means = own.groupby(["score", "radius_px"])["value"].agg(lambda v: v.mean(skipna=False))
    order = [(k, int(r)) for k in f["scores"] for r in sorted(f["radii_px"])]
    known = [k for k in order if math.isfinite(means[k])]
    best = max(known or order[:1], key=lambda k: means[k] if known else 0.0)               # the first of equal values
    return {"score": best[0], "radius_px": best[1], "primary": float(means[best]), "supported": bool(known),
            "all": [{"score": k[0], "radius_px": k[1], "primary": float(means[k])} for k in order]}


# ---------------------------------------------------------------------------------------------------------------------
# One list
# ---------------------------------------------------------------------------------------------------------------------


def validation_cutoffs(s: Study, curves: Mapping[str, T.Ranked]) -> dict[str, float]:
    """The cutoff of each view with the best recall within the budget, for the deployed list of Run 1.

    .. code-block:: python

        validation_cutoffs(s, {"Z": ranked_z, "F": ranked_f})["Z"]
    """
    on_validation(s, "a cutoff")
    return {k: curves[k].real_cutoff(float(s.cfg["evaluation"]["budget"]))["cutoff"] for k in KINDS}


def score_result(s: Study, system: str, seed: int, table: pd.DataFrame, pool: Executor | None,
                 cutoffs: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Score the deployed list of a result and, for a learned system, the same candidates before the flow.

    Run 1 derives the cutoffs from the deployed list; Run 2 must pass the frozen ones. The raw list and all matching
    radii always use those of the deployed list, and the brightness that was measured once at the common anchors.

    .. code-block:: python

        score_result(s, "ordinary", 0, pd.read_parquet(path), pool)["lists"]["ordinary"]["cutoffs"]["Z"]
    """
    t, e = T.load_tables(s), s.cfg["evaluation"]
    table = T.measured(s, t, table, pool)
    record, refined = score_list(s, t, system, seed, table, pool, cutoffs)
    out: dict[str, Any] = {"lists": {system: record}, "flow": []}
    if system not in RAW:
        return out
    out["lists"][RAW[system]], raw = score_list(s, t, RAW[system], seed, view(table, "raw"), pool, record["cutoffs"])
    out["flow"] = [x for r in e["radii_px"] for x in T.flow_rows(t, raw[r], refined[r], record["cutoffs"], float(r),
                                                                 e["pair_main_px"], system=system, seed=int(seed))]
    return out


def score_list(s: Study, t: SplitTables, system: str, seed: int, table: pd.DataFrame, pool: Executor | None,
               cutoffs: Mapping[str, float] | None) -> tuple[dict[str, Any], dict[float, pd.DataFrame]]:
    """Match one list at every radius and write its events, its counts at the cutoff of each view and its site
    outcomes; returns the record and the events by radius. Only without ``cutoffs`` a cutoff is searched for.

    .. code-block:: python

        score_list(s, t, "ordinary", 0, measured_table, pool, None)[0]["recall_at_budget"]["Z"]
    """
    e, p = s.cfg["evaluation"], paths(s, system, seed)
    budget, one, use = float(e["budget"]), np.ones((1, t.ctx.n_families)), T.scopes(t)
    labels, events = {"system": system, "seed": int(seed)}, {}
    for radius in e["radii_px"]:
        events[radius] = T.match_list(s, t, table, float(radius), pool)
        write_table(p[f"events{radius_name(s, radius)}"], events[radius])
    ev = events[e["match_px"]]
    curves = {k: T.Ranked.build(s, t, ev, mask) for k, mask in use.items()}
    chosen = validation_cutoffs(s, curves) if cutoffs is None else {k: float(cutoffs[k]) for k in KINDS}
    sites = T.site_table(t, ev, chosen, float(e["match_px"]))
    write_table(p["sites"], sites)
    where, distance = t.ctx.refs["frame"].to_numpy(), sites["distance"].to_numpy()
    counts = [T.count_rows(t, ev, curves[k], mask, chosen[k[0]], e["band"], **labels, scope=k)
              for k, mask in use.items()]
    errors = [T.error_rows(distance, mask[where], **labels, scope=k) for k, mask in use.items()]
    per_frame = np.bincount(table["frame"].to_numpy()[table["suppressor_2"].to_numpy() < 0],
                            minlength=len(t.ctx.frames))
    return {**labels, "cutoffs": chosen, "counts": counts, "errors": errors,
            "recall_at_budget": {k: float(curves[k].at_budget(one, budget)["all"][0]) for k in KINDS},
            "proposals": len(table), "kept_per_frame": float(per_frame.mean()),
            "frames_without_detections": int((per_frame == 0).sum())}, events


def rescue_rows(s: Study, t: SplitTables, system: str, seed: int, base_seed: int) -> list[dict[str, Any]]:
    """Sites that a system finds and Spotiflow of the paired seed misses, and the reverse, at their real cutoffs.

    ``spotiflow_candidate`` and ``own_candidate`` say whether the full list had any candidate within 2 px, so a
    missing candidate is separated from one that ranked too low.

    .. code-block:: python

        rescue_rows(s, t, "ordinary", 0, 0)[0]
    """
    own, base = (pd.read_parquet(paths(s, *k)["sites"]) for k in ((system, seed), (BASE, base_seed)))
    refs, frames = t.ctx.refs, t.ctx.frames
    seen = np.where(refs["visible"], "visible", np.where(refs["valid_C"], "at or below the cutoff", "undefined"))
    table = pd.DataFrame({
        "view": frames["kind"].to_numpy()[refs["frame"]], "angle": frames["alpha_mrad"].to_numpy()[refs["frame"]],
        "visibility": seen, "spotiflow_candidate": base["candidate"], "own_candidate": own["candidate"], "sites": 1,
        "rescues": own["found"] & ~base["found"], "losses": ~own["found"] & base["found"],
        "both": own["found"] & base["found"], "neither": ~own["found"] & ~base["found"]})
    keys = ["view", "angle", "visibility", "spotiflow_candidate", "own_candidate"]
    out = table.groupby(keys, as_index=False).sum()
    return out.assign(system=system, seed=int(seed), base_seed=int(base_seed)).to_dict("records")


def pair_rescue_rows(s: Study, t: SplitTables, system: str, seed: int, base_seed: int) -> list[dict[str, Any]]:
    """Close pairs that a system resolves and Spotiflow of the paired seed does not, and the reverse, at their real
    cutoffs, by separation, view and angle. Both errors must lie within the smaller of 2 px and half the separation.

    .. code-block:: python

        pair_rescue_rows(s, t, "ordinary", 0, 0)[0]["rescues"]
    """
    e, p = s.cfg["evaluation"], t.ctx.pairs
    own, base = (T.pair_found(t, pd.read_parquet(paths(s, *k)["sites"], columns=["distance"])["distance"].to_numpy(),
                              float(e["match_px"])) for k in ((system, seed), (BASE, base_seed)))
    d, frame, out = p["separation_px"].to_numpy(), p["frame"].to_numpy(), []
    for name, (low, high) in pair_groups(e["pair_edges_px"], e["pair_main_px"]).items():
        near = (d >= low) & (d < high)
        for scope, use in T.scopes(t).items():
            here = use[frame] & near
            out.append({"group": name, "scope": scope, "pairs": int(here.sum()), "both": int((here & own & base).sum()),
                        "rescues": int((here & own & ~base).sum()), "losses": int((here & ~own & base).sum()),
                        "system": system, "seed": int(seed), "base_seed": int(base_seed)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Family resamples
# ---------------------------------------------------------------------------------------------------------------------


def family_rows(s: Study, n_families: int) -> np.ndarray:
    """Family multiplicities: every family once, then the resamples that all systems, seeds and views share.

    .. code-block:: python

        family_rows(s, 37).shape        # (2001, 37)
    """
    b = s.cfg["evaluation"]["bootstrap"]
    return np.vstack([np.ones((1, n_families)), bootstrap_multiplicity(n_families, int(b["draws"]),
                                                                       int(b["seed"]))]).astype(np.int64)


def draw_task(job: tuple[Study, str, int, str, float, float]
              ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], pd.DataFrame | None]:
    """All quantities ``<group>@<point>|<scope>`` of one list in one scope over the family rows, its point table, and
    for a whole view its curve up to twice the budget.

    Points: ``50`` counted false positives per frame, ``50_1px`` and ``50_0.5px`` with stricter matching, ``recall`` at
    the common recall of the view and ``cutoff`` for the real list. ``ap`` and ``irap`` have no point.

    .. code-block:: python

        draw_task((s, "ordinary", 0, "Z", 0.3, 0.41))[0]["all@50|Z"][0]
    """
    s, system, seed, scope, cutoff, target = job
    t, e, p = T.load_tables(s), s.cfg["evaluation"], paths(s, system, seed)
    use, main, budget = T.scopes(t)[scope], scope in KINDS, float(e["budget"])
    m = family_rows(s, t.ctx.n_families)
    ev = pd.read_parquet(p["events"], columns=EVENTS)
    r = T.Ranked.build(s, t, ev, use)
    out = {f"{k}@{budget:g}": v for k, v in r.at_budget(m, budget).items()}
    out |= {f"{k}@cutoff": v for k, v in r.at_cutoff(m, cutoff).items()}
    if math.isfinite(target):
        out |= {f"{k}@recall": v for k, v in r.at_recall(m, target, AT_RECALL).items()}
    out["ap"], out["irap"] = r.areas(m)
    rows = T.ranked_rows(T.Ranked.build(s, t, ev, use, strata=True) if main else r, e["fp_marks"],
                         target if math.isfinite(target) else None, s.r7["evaluation"], system=system, seed=int(seed),
                         scope=scope, radius_px=float(e["match_px"]))
    curve = S7.curve_rows(r.c, 2 * budget, 200, system=system, seed=int(seed), scope=scope) if main else None
    del ev, r
    for radius in e["radii_px"]:
        end = radius_name(s, radius)
        if not end:
            continue
        near = T.Ranked.build(s, t, pd.read_parquet(p[f"events{end}"], columns=EVENTS), use, float(radius))
        out |= {f"{k}@{budget:g}{end}": v for k, v in near.at_budget(m, budget, FEW).items() if k in FEW}
        rows += T.ranked_rows(near, e["fp_marks"], None, s.r7["evaluation"], FEW, system=system, seed=int(seed),
                              scope=scope, radius_px=float(radius))
    return {f"{k}|{scope}": np.asarray(v, np.float64) for k, v in out.items()}, rows, curve


def _cutoff(cutoffs: Mapping[str, Mapping[str, float]], system: str, seed: int, kind: str) -> float:
    """The frozen cutoff of a list; a raw list has that of its system."""
    return float(cutoffs[fit_name(SOURCE.get(system, system), seed)][kind])


def draw_all(s: Study, results: Sequence[tuple[str, int]], cutoffs: Mapping[str, Mapping[str, float]],
             targets: Mapping[str, float], workers: int) -> list[Path]:
    """Compute and save the family resamples and the point tables of several lists in all scopes.

    .. code-block:: python

        draw_all(s, [("ordinary", 0), ("ordinary-raw", 0)], choices["cutoffs"], choices["targets"], 64)
    """
    names = list(T.scopes(T.load_tables(s)))
    # The large scopes come first, so that no worker starts one at the end.
    jobs = sorted(((s, system, seed, scope, _cutoff(cutoffs, system, seed, scope[0]), float(targets[scope[0]]))
                   for system, seed in results for scope in names), key=lambda j: len(j[3]))
    with decode_pool(min(workers, len(jobs))) as pool:
        parts = list(pool.map(draw_task, jobs))
    written = []
    for system, seed in results:
        own = [x for j, x in zip(jobs, parts, strict=True) if (j[1], j[2]) == (system, seed)]
        p = paths(s, system, seed)
        p["draws"].parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p["draws"], **{k: v for x, _, _ in own for k, v in x.items()})
        write_table(p["points"], pd.DataFrame([r for _, rows, _ in own for r in rows]))
        write_table(p["curves"], pd.concat([c for _, _, c in own if c is not None], ignore_index=True))
        written += [p["draws"], p["points"], p["curves"]]
    return written


def load_draws(s: Study, system: str, seeds: Sequence[int]) -> list[dict[str, np.ndarray]]:
    """The saved resamples of a system, one mapping per learned seed; the one FCU-Net result is repeated.

    The mean of both views is added under the scopes ``ZF`` and ``ZF_1`` to ``ZF_4``.

    .. code-block:: python

        load_draws(s, "ordinary", [0, 1])[1]["all@50|ZF"][0]
    """
    out: list[dict[str, np.ndarray]] = []
    for seed in seeds if system != FCUNET else [0]:
        with np.load(paths(s, system, seed)["draws"]) as z:
            own = {k: z[k] for k in z.files}
        for scope, members in PAIRED.items():
            for q in [k.split("|")[0] for k in own if k.endswith(f"|{members[0]}")]:
                if all(f"{q}|{x}" in own for x in members):
                    own[f"{q}|{scope}"] = np.mean([own[f"{q}|{x}"] for x in members], axis=0)
        out.append(own)
    return out if system != FCUNET else out * len(seeds)


# ---------------------------------------------------------------------------------------------------------------------
# Effects and the scorecard
# ---------------------------------------------------------------------------------------------------------------------


def seed_effects(draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]], new: str, reference: str, quantity: str
                 ) -> list[np.ndarray]:
    """``new - reference`` over the family rows, one array per seed.

    .. code-block:: python

        seed_effects(draws, "ordinary", "spotiflow", "all@50|ZF")[0][0]
    """
    return [a[quantity] - b[quantity] for a, b in zip(draws[new], draws[reference], strict=True)]


def effect_table(draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]], contrasts: Sequence[tuple[str, str]]
                 ) -> pd.DataFrame:
    """Every paired effect with both seeds and its pointwise interval, one row per contrast, quantity and scope.

    .. code-block:: python

        effect_table(draws, CONTRASTS).query("quantity == 'all@50' and scope == 'ZF'")
    """
    rows = []
    for new, reference in contrasts:
        for key in draws[new][0]:
            if key not in draws[reference][0]:
                continue
            quantity, scope = key.split("|")
            e = effect(seed_effects(draws, new, reference, key))
            rows.append({"new": new, "reference": reference, "quantity": quantity, "scope": scope,
                         "value_new": float(np.mean([d[key][0] for d in draws[new]])),
                         "value_reference": float(np.mean([d[key][0] for d in draws[reference]])),
                         **{f"effect_seed{k}": v for k, v in enumerate(e["seeds"])},
                         **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}})
    return pd.DataFrame(rows)


FLOW_CARD = {"recall": "all@50", "recall_1px": "all@50_1px", "recall_0.5px": "all@50_0.5px", "weak_recall": "weak@50",
             "visible_recall": "visible@50", "pair_recall": "pair_primary@50", "pair_recall_1px": "pair_primary@50_1px",
             "recall_at_cutoff": "all@cutoff", "precision": "precision@cutoff", "bright_fp": "bright_fp@50",
             "count_ap": "ap", "ir_ap": "irap"}
SCORECARD = {"recall": "all@50", "weak_recall": "weak@50", "visible_recall": "visible@50",
             "precision": "precision@cutoff", "recall_at_cutoff": "all@cutoff", "f1": "f1@cutoff",
             "count_ap": "ap", "strength_recall": "strength@50", "ir_ap": "irap", "bright_fp": "bright_fp@50"}


def scorecard(draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]], latency: pd.DataFrame | None,
              names: Mapping[str, str]) -> pd.DataFrame:
    """One row per system: mean of both views and seeds, each seed, and milliseconds per frame with decoding.

    .. code-block:: python

        scorecard(draws, latency, {"ordinary": "Ordinary DETR"})[["system", "recall", "count_ap"]]
    """
    rows = []
    for system in (*FITTED, FCUNET):
        if system not in draws:
            continue
        row: dict[str, Any] = {"system": system, "name": names[system]}
        for column, quantity in SCORECARD.items():
            seeds = [float(d[f"{quantity}|ZF"][0]) for d in draws[system]]
            row[column] = float(np.mean(seeds))
            if system != FCUNET:
                row |= {f"{column}_seed{k}": v for k, v in enumerate(seeds)}
        if latency is not None:
            own = latency[latency["system"] == system]
            for r in own.to_dict("records"):
                row[f"latency_ms_batch{int(r['batch'])}"] = float(r["network_ms"] + r["decoder_ms"])
        rows.append(row)
    return pd.DataFrame(rows)


def flow_card(draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]]) -> pd.DataFrame:
    """Every main value of each learned system before and after the flow, with the paired pointwise interval.

    .. code-block:: python

        flow_card(draws).query("quantity == 'recall_0.5px'")[["system", "raw", "refined", "delta", "low", "high"]]
    """
    rows = []
    for system, raw in RAW.items():
        for name, quantity in FLOW_CARD.items() if system in draws else ():
            key = f"{quantity}|ZF"
            e = effect(seed_effects(draws, system, raw, key))
            rows.append({"system": system, "quantity": name, "raw": float(np.mean([d[key][0] for d in draws[raw]])),
                         "refined": float(np.mean([d[key][0] for d in draws[system]])),
                         **{f"effect_seed{k}": v for k, v in enumerate(e["seeds"])},
                         **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}})
    return pd.DataFrame(rows)


__all__ = ["AT_RECALL", "FLOW_CARD", "SCORECARD", "choose_recipe", "draw_all", "draw_task", "effect_table",
           "family_rows", "flow_card", "lists_of", "load_draws", "on_validation", "pair_rescue_rows", "paths",
           "radius_name", "recipe_rows", "rescue_rows", "score_list", "score_result", "scorecard", "seed_effects",
           "validation_cutoffs"]
