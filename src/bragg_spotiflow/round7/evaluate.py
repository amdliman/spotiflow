"""The paired evaluation: scoring, family bootstrap, the primary decision, its seal, and only then the other views.

Order of the work: every main fit is scored on the primary panel; the common recall targets come from the Original
fits; all family draws are computed with the same multiplicities; the effects and the primary decision are written; the
receipt ``primary`` seals them with all cutoffs. The additional views of the same parents are opened after that, at the
frozen cutoffs, and cannot change the decision.

.. code-block:: python

    evaluate_primary(s, workers=60)["primary"]["recommendation"]["action"]
    evaluate_additional(s, workers=60)
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round5.curves import FP_GROUPS
from bragg_spotiflow.round5.scoring import SplitTables
from bragg_spotiflow.round7 import decisions as D
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7.census import ANGLES, write_table
from bragg_spotiflow.round7.settings import KINDS, Settings, fit_name, main_fits, receipt, science_sha256, write_receipt
from bragg_spotiflow.train import decode_pool

REFERENCE, NEW = "Original", "Mixed"
PRIMARY = ("weak@50", "ZF")                             # quantity and scope of the primary endpoint
RATES = ("fp", "undefined_fp", *FP_GROUPS)
AT_RECALL = ("fp", "undefined_fp", *FP_GROUPS, "weak", "visible", "visible_weak", "bright_ref", "strong_quarter")
EVENT_COLUMNS = ["frame", "logit", "status", "ref", "dist", "bright", "brightest", "bright_C", "valid_I"]
GUARDS = {"visible sites": "visible", "bright true sites": "bright_ref"}
JUDGED = {"weak sites": "weak", **GUARDS}
JUDGED_SCOPES = ("U", "Z", "F", "U_4", "ZF_4")
BALANCED = ("weak", "visible_weak", "visible", "bright_ref", "all", "pair_primary")


# ---------------------------------------------------------------------------------------------------------------------
# Scoring tasks
# ---------------------------------------------------------------------------------------------------------------------


def score_task(job: tuple[Settings, str, int, str, bool, int]) -> dict[str, Any]:
    """Score one fit on one part completely (a pool task with decoder processes of its own); finished work is kept.

    .. code-block:: python

        score_task((s, "Mixed", 0, "primary", True, 15))["cutoffs"]
    """
    s, arm, seed, part, matched, workers = job
    name = part if matched else f"{part}-unmatched"
    unit = f"scored-{fit_name(arm, seed)}-{name}"
    done = receipt(s, unit)
    if done is not None:
        return done["record"]
    if receipt(s, f"proposals-{fit_name(arm, seed)}-{part}", hashes=True) is None:
        raise RuntimeError(f"the proposals of {fit_name(arm, seed)} on the {part} part are missing or changed")
    cutoffs = None if part == "primary" else S.seal_record(s)["cutoffs"][fit_name(arm, seed)]
    with decode_pool(workers) as pool:
        record = S.score_fit(s, arm, seed, part, pool, cutoffs, matched)
    write_receipt(s, unit, "evaluation", list(S.result_paths(s, arm, seed, name).values()), record)
    return record


def score_all(s: Settings, fits: Sequence[tuple[str, int]], part: str, workers: int, matched: bool = True
              ) -> dict[str, dict[str, Any]]:
    """Score several fits side by side on the available processes.

    .. code-block:: python

        score_all(s, main_fits(s), "primary", 60)["Mixed-s0"]["cutoffs"]
    """
    jobs = [(s, a, k, part, matched, max(1, workers // len(fits))) for a, k in fits]
    with decode_pool(len(fits)) as pool:
        return {fit_name(a, k): r for (a, k), r in zip(fits, pool.map(score_task, jobs), strict=True)}


def read_points(s: Settings, fits: Sequence[tuple[str, int]], part: str = "primary") -> pd.DataFrame:
    """The ranked points of several fits in one table.

    .. code-block:: python

        read_points(s, main_fits(s)).query("group == 'weak' and fp_per_frame == 50 and angle == 'all'")
    """
    return pd.concat([pd.read_parquet(S.result_paths(s, a, k, part)["points"]) for a, k in fits], ignore_index=True)


def recall_targets(s: Settings, points: pd.DataFrame, reference: str = REFERENCE) -> dict[str, float]:
    """Per kind of view: the lower all-site recall of the two reference seeds at the main budget, frozen afterwards.

    .. code-block:: python

        recall_targets(s, read_points(s, main_fits(s)))["Z"]
    """
    e = s.r5["evaluation"]
    p = points[(points["arm"] == reference) & (points["group"] == "all") & (points["angle"] == "all")
               & (points["fp_per_frame"] == e["budget"]) & (points["radius_px"] == e["match_radius_px"])]
    out = {}
    for kind in KINDS:
        values = p.loc[p["kind"] == kind, "value"]
        out[kind] = float(values.min()) if len(values) and values.notna().all() else float("nan")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Family draws
# ---------------------------------------------------------------------------------------------------------------------


def family_rows(s: Settings, n_families: int) -> np.ndarray:
    """The family weights shared by all arms, seeds, views and endpoints.

    .. code-block:: python

        family_rows(s, 37).shape
    """
    b = s.r5["evaluation"]["bootstrap"]
    return D.multiplicities(n_families, int(b["draws"]), int(b["seed"]))


def draw_task(job: tuple[Settings, str, int, str, float]) -> dict[str, np.ndarray]:
    """Every bootstrapped quantity of one fit in one scope, as ``<group>@<point>|<scope>`` (a pool task).

    Points: ``10``, ``25``, ``50`` false positives per frame, ``50_1px`` with 1 px matching, and ``recall`` at the
    frozen recall target of the kind. ``families:<group>|<scope>`` marks the families that have such sites.

    .. code-block:: python

        draw_task((s, "Mixed", 0, "Z", 0.41))["weak@50|Z"][0]
    """
    s, arm, seed, scope, target = job
    t, e = S.load_context(s, "primary"), s.r5["evaluation"]
    angle = scope.partition("_")[2]
    use, m = S.scopes(t)[scope], family_rows(s, t.ctx.n_families)
    ev = S.load_events(s, arm, seed, "primary", columns=EVENT_COLUMNS)
    own = {k: v for k, v in S.strata(t).items() if k in ("below_cutoff_weak", "undefined_weak")}
    c = S.kind_curves(s, t, ev, use, groups=own)
    out = {f"{k}@50": c_value for k, c_value in values(c.at_budget(m, float(e["budget"])), c.names()).items()}
    out["ap"] = c.ap(m)
    if np.isfinite(target):
        out |= {f"{k}@recall": v for k, v in values(c.at_recall(m, target, AT_RECALL), AT_RECALL).items()}
    if not angle:
        few = ["weak", "visible_weak", "visible", "bright_ref", "all", "pair_primary"]
        for mark in (x for x in e["fp_marks"] if x != e["budget"]):
            out |= {f"{k}@{mark:g}": v for k, v in values(c.at_budget(m, float(mark), few), few).items()}
        near = S.load_events(s, arm, seed, "primary", radius=1.0, columns=EVENT_COLUMNS)
        close = S.kind_curves(s, t, near, use, float(e["sensitivity_match_px"]))
        out |= {f"{k}@50_1px": v for k, v in values(close.at_budget(m, float(e["budget"]), few), few).items()}
    out |= {f"families:{k}": c.totals[k] > 0 for k in c.names()}
    return {f"{k}|{scope}": np.asarray(v) for k, v in out.items()}


def values(point: Mapping[str, np.ndarray], names: Sequence[str]) -> dict[str, np.ndarray]:
    """The group values of a point without its brackets.

    .. code-block:: python

        values(c.at_budget(m, 50.0), c.names())["weak"]
    """
    return {k: point[k] for k in names if k in point}


def draws_path(s: Settings, arm: str, seed: int) -> Path:
    """File of the family draws of a fit."""
    return s.layout.scores / f"{fit_name(arm, seed)}_draws.npz"


def draw_all(s: Settings, fits: Sequence[tuple[str, int]], targets: Mapping[str, float], workers: int) -> list[Path]:
    """Compute and save the family draws of several fits in all scopes.

    .. code-block:: python

        draw_all(s, main_fits(s), targets, 24)
    """
    names = [k for k in S.scopes(S.load_context(s, "primary")) if k != "pooled"]
    jobs = [(s, a, k, scope, float(targets[scope[0]])) for a, k in fits for scope in names]
    with decode_pool(min(workers, len(jobs))) as pool:
        parts = list(pool.map(draw_task, jobs))
    paths = []
    for i, (a, k) in enumerate(fits):
        merged = {key: v for p in parts[i * len(names):(i + 1) * len(names)] for key, v in p.items()}
        paths.append(draws_path(s, a, k))
        np.savez_compressed(paths[-1], **merged)
    return paths


def load_draws(s: Settings, arm: str, seeds: Sequence[int]) -> list[dict[str, np.ndarray]]:
    """The saved draws of an arm, one mapping per seed.

    .. code-block:: python

        load_draws(s, "Mixed", [0, 1])[0]["weak@50|Z"][0]
    """
    out = []
    for k in seeds:
        with np.load(draws_path(s, arm, k)) as z:
            out.append({key: z[key] for key in z.files})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------------------------------------------------


def paired_effects(new: Sequence[Mapping[str, np.ndarray]], reference: Sequence[Mapping[str, np.ndarray]],
                   m: np.ndarray) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Every effect of one arm against another: ``(quantity, scope, measure)`` -> effect with both arms' values.

    Differences are taken within a seed, zone and free views count equally within a seed (``ZF``), and the seeds are
    averaged last. ``reduction`` is ``1 - new / reference``, formed per seed and kind before any average.

    .. code-block:: python

        paired_effects(mixed, original, m)["weak@50", "ZF", "difference"]["delta"]
    """
    keys = [k for k in new[0] if not k.startswith("families:")]
    quantities = list(dict.fromkeys(k.split("|")[0] for k in keys))
    scopes = list(dict.fromkeys(k.split("|")[1] for k in keys))
    pairs = {"ZF": ("Z", "F")} | {f"ZF_{a}": (f"Z_{a}", f"F_{a}") for a in ANGLES}
    out = {}
    for q in quantities:
        group = q.split("@")[0]
        for scope in (*scopes, *pairs):
            members = pairs.get(scope, (scope,))
            if any(f"{q}|{x}" not in d for x in members for d in (*new, *reference)):
                continue
            mark = [f"families:{group}|{x}" for x in members]
            known = np.logical_or.reduce([new[0][k] for k in mark]) if all(k in new[0] for k in mark) else None
            a, b = ([np.stack([d[f"{q}|{x}"] for x in members]) for d in side] for side in (new, reference))
            measures = {"difference": [(x - y).mean(axis=0) for x, y in zip(a, b, strict=True)]}
            if group in RATES:
                measures["reduction"] = [D.reduction(x, y).mean(axis=0) for x, y in zip(a, b, strict=True)]
            for measure, per_seed in measures.items():
                out[q, scope, measure] = D.effect(per_seed, m, known) | {
                    "new": [float(x[:, 0].mean()) for x in a], "reference": [float(y[:, 0].mean()) for y in b]}
    return out


def effect_table(effects: Mapping[tuple[str, str, str], Mapping[str, Any]], new: str, reference: str,
                 seeds: Sequence[int]) -> pd.DataFrame:
    """One row per effect, for the tables and figures.

    .. code-block:: python

        effect_table(effects, "Mixed", "Original", [0, 1]).query("quantity == 'weak@50'")
    """
    rows = []
    for (q, scope, measure), e in effects.items():
        left = [r["delta"] for r in e["without_family"] if np.isfinite(r["delta"])]
        rows.append({"quantity": q, "scope": scope, "measure": measure, "new": new, "reference": reference,
                     **{f"new_seed{k}": v for k, v in zip(seeds, e["new"], strict=True)},
                     **{f"reference_seed{k}": v for k, v in zip(seeds, e["reference"], strict=True)},
                     **{f"effect_seed{k}": v for k, v in zip(seeds, e["seeds"], strict=True)},
                     **{k: e[k] for k in ("delta", "low", "high", "valid", "draws", "families")},
                     "omitting_one_family_low": min(left, default=np.nan),
                     "omitting_one_family_high": max(left, default=np.nan)})
    return pd.DataFrame(rows)


def compare(s: Settings, new: str, reference: str, seeds: Sequence[int], problems: Sequence[str] = ()
            ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """The declared weak-site decision for one arm against another from their saved draws, and all effects.

    The complete rule, safeguards and flags included, is repeated without each family. The last table holds the
    values behind that, one row per judged quantity, scope and omitted family.

    .. code-block:: python

        decision, table, omitted = compare(s, "Mixed", "Original", [0, 1])
    """
    rules, first, second = s.r7["rules"], load_draws(s, new, seeds), load_draws(s, reference, seeds)
    m = family_rows(s, len(first[0]["families:weak|Z"]))
    effects = paired_effects(first, second, m)

    def change(group: str, scope: str, family: int | None = None) -> dict[str, Any]:
        e = effects[f"{group}@50", scope, "difference"]
        return e if family is None else D.without(e, family)

    def judge(family: int | None = None, **more: Any) -> dict[str, Any]:
        guards = {name: D.guard(change(g, "ZF", family), -float(rules["safeguard"])) for name, g in GUARDS.items()}
        flags = D.trade_offs({text: {x: change(g, x, family) for x in JUDGED_SCOPES} for text, g in JUDGED.items()},
                             float(rules["u_drop"]))
        return D.decide("weak", change("weak", "ZF", family), guards, flags, rules, **more)

    others = [judge(f)["recommendation"]["action"] for f in range(m.shape[1])]
    decision = judge(problems=problems, omitted=others)
    signs = {x: float(np.sign(change("weak", x)["delta"])) for x in ("U", "Z", "F")}
    decision |= {
        "comparison": {"new": new, "reference": reference, "seeds": list(seeds), "endpoint":
                       "mean of zone and free weak-site recall at 50 counted false positives per frame, 2 px"},
        "each_view": {x: summary(change("weak", x)) for x in ("U", "Z", "F", *(f"ZF_{a}" for a in ANGLES), "U_4")},
        "safeguards_each_view": {text: {x: summary(change(g, x)) for x in JUDGED_SCOPES}
                                 for text, g in GUARDS.items()},
        "disagreements": [text for text, hit in (
            ("zone and free views change in opposite directions", signs["Z"] * signs["F"] < 0),
            ("original views change against zone and free views", signs["U"] * (signs["Z"] + signs["F"]) < 0),
            ("the two seeds disagree", np.prod(np.sign(change("weak", "ZF")["seeds"])) < 0)) if hit]}
    omitted = [{"quantity": f"{g}@50", "scope": x, **{k: v for k, v in r.items() if k != "seeds"},
                **{f"effect_seed{k}": v for k, v in zip(seeds, r["seeds"], strict=True)}, "action": others[r["family"]]}
               for g in JUDGED.values() for x in (*JUDGED_SCOPES, "ZF") for r in change(g, x)["without_family"]]
    return decision, effect_table(effects, new, reference, seeds), pd.DataFrame(omitted)


def with_family_names(decision: dict[str, Any], names: Sequence[str]) -> dict[str, Any]:
    """Replace family numbers by names in the lists of families whose omission changes something.

    .. code-block:: python

        with_family_names(decision, names)["support"]["action_changes_without"]
    """
    support = decision["support"]
    return decision | {"support": support | {k: [names[i] for i in v] for k, v in support.items()
                                             if k.endswith("_without")}}


def summary(e: Mapping[str, Any]) -> dict[str, Any]:
    """An effect without its values for every omitted family.

    .. code-block:: python

        summary(effects["weak@50", "U", "difference"])
    """
    return {k: v for k, v in e.items() if k != "without_family"}


# ---------------------------------------------------------------------------------------------------------------------
# Equal families
# ---------------------------------------------------------------------------------------------------------------------


def family_recalls(s: Settings, fits: Sequence[tuple[str, int]], part: str = "primary") -> pd.DataFrame:
    """Recall within every family at the pooled operating point, long format, for sites with a reference.

    .. code-block:: python

        family_recalls(s, main_fits(s)).query("group == 'weak'")
    """
    rows = []
    for a, k in fits:
        f = pd.read_parquet(S.result_paths(s, a, k, part)["families"])
        f = f[f["kind"].isin(KINDS)]
        for g in BALANCED:
            total = f[f"{g}_total"].to_numpy(float)
            rows.append(pd.DataFrame({"arm": a, "seed": k, "kind": f["kind"], "family": f["family"], "group": g,
                                      "found": f[g], "total": total,
                                      "recall": np.divide(f[g], total, out=np.full(len(f), np.nan),
                                                          where=total > 0)}))
    return pd.concat(rows, ignore_index=True)


def balanced_table(recalls: pd.DataFrame, new: str = NEW, reference: str = REFERENCE) -> pd.DataFrame:
    """Family-balanced recall: every family with sites counts the same, per seed, kind and group.

    .. code-block:: python

        balanced_table(family_recalls(s, main_fits(s))).query("group == 'weak'")
    """
    wide = recalls.pivot_table(index=["group", "kind", "seed", "family"], columns="arm", values="recall",
                               dropna=False).reset_index()
    wide["difference"] = wide[new] - wide[reference]
    out = wide.groupby(["group", "kind", "seed"], as_index=False).agg(
        **{x: (x, "mean") for x in (new, reference, "difference")}, families=("difference", "count"),
        families_without_sites=("difference", lambda v: int(v.isna().sum())))
    both = out[out["kind"].isin(("Z", "F"))].groupby(["group", "seed"], as_index=False).agg(
        **{x: (x, "mean") for x in (new, reference, "difference")}, families=("families", "min"),
        families_without_sites=("families_without_sites", "max")).assign(kind="ZF")
    return pd.concat([out, both], ignore_index=True)


def family_weights(recalls: pd.DataFrame, names: Sequence[str]) -> dict[str, Any]:
    """Effective number of families behind the pooled weak recall of each kind, and the largest contributions.

    .. code-block:: python

        family_weights(recalls, families)["Z"]["effective_families"]
    """
    out = {}
    one = recalls[(recalls["group"] == "weak")].drop_duplicates(["kind", "family"])
    for kind, g in one.groupby("kind"):
        share = g["total"].to_numpy(float) / max(g["total"].sum(), 1)
        order = np.argsort(-share, kind="stable")[:5]
        out[str(kind)] = {"weak_sites": int(g["total"].sum()), "families": int((share > 0).sum()),
                          "effective_families": float(1 / (share**2).sum()) if share.any() else 0.0,
                          "largest": [{"family": names[int(g["family"].iloc[i])], "share": float(share[i])}
                                      for i in order]}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Views that nearly repeat each other
# ---------------------------------------------------------------------------------------------------------------------


def repeated_views(s: Settings, children: Sequence[str]) -> list[str]:
    """Views to leave out in the sensitivity check: the second of every flagged pair among ``children``.

    A pair is flagged if its patterns correlate above the candidate limit or its requested directions are parallel.

    .. code-block:: python

        repeated_views(s, t.ctx.frames["child_uuid"].unique())
    """
    pairs = pd.read_parquet(s.layout.manifest / "near_duplicates.parquet")
    hit = pairs[(pairs["candidate"].astype(bool) | pairs["parallel"].astype(bool))
                & pairs["first"].isin(children) & pairs["second"].isin(children)]
    return sorted(set(hit["second"]))


def without_repeats(s: Settings, fits: Sequence[tuple[str, int]]) -> dict[str, Any]:
    """The primary gain without flagged repeated views of the primary panel, at the same budget.

    .. code-block:: python

        without_repeats(s, main_fits(s))["views_left_out"]
    """
    t = S.load_context(s, "primary")
    drop = repeated_views(s, t.ctx.frames["child_uuid"].unique())
    if not drop:
        return {"views_left_out": [], "note": "no view of the primary panel is flagged; the result is unchanged"}
    keep = ~t.ctx.frames["child_uuid"].isin(drop).to_numpy()
    one, recall = np.ones((1, t.ctx.n_families), np.int64), {}
    for a, k in fits:
        ev = S.load_events(s, a, k, "primary", columns=EVENT_COLUMNS)
        value = [S.kind_curves(s, t, ev, S.scopes(t)[x] & keep).at_budget(one, float(s.r5["evaluation"]["budget"]),
                                                                          ["weak"])["weak"][0] for x in ("Z", "F")]
        recall[a, k] = float(np.mean(value))
    seeds = sorted({k for _, k in fits})
    gains = [recall[NEW, k] - recall[REFERENCE, k] for k in seeds]
    return {"views_left_out": drop, "gain_per_seed": gains, "gain": float(np.mean(gains))}


# ---------------------------------------------------------------------------------------------------------------------
# Primary evaluation and its seal
# ---------------------------------------------------------------------------------------------------------------------


def input_problems(s: Settings) -> list[str]:
    """Reasons why the comparison is not valid: missing fits, unequal initial weights, horizons or frames.

    .. code-block:: python

        input_problems(s)        # []
    """
    out, fits, start = [], {}, {}
    for a, k in main_fits(s):
        name = fit_name(a, k)
        fit, proposals = receipt(s, f"fit-{name}"), receipt(s, f"proposals-{name}-primary")
        if fit is None or proposals is None:
            out.append(f"{name} is incomplete")
            continue
        if proposals["record"]["checkpoint_sha256"] != fit["record"]["checkpoint_sha256"]:
            out.append(f"{name} was inferred from another checkpoint")
        fits[name] = fit["record"]["updates"], proposals["record"]["statistics"]["frames"]
        start.setdefault(k, set()).add(read_json(s.layout.fit_dir(a, k) / "fit.json")["init"]["detector"])
    if len(set(fits.values())) > 1:
        out.append(f"unequal updates or frames: {fits}")
    return out + [f"seed {k}: the arms start from different weights" for k, v in start.items() if len(v) > 1]


def evaluate_primary(s: Settings, workers: int) -> dict[str, Any]:
    """Score the main fits, compute all effects, decide and seal; returns the content of ``decisions.json``.

    .. code-block:: python

        evaluate_primary(s, 60)["primary"]["effect"]["delta"]
    """
    done = receipt(s, S.SEAL, hashes=True)
    if done is not None:
        return read_json(s.layout.root / "decisions.json")
    problems, fits, seeds = input_problems(s), main_fits(s), [int(k) for k in s.r7["training"]["seeds"]]
    if problems:
        raise RuntimeError("; ".join(problems))
    records = score_all(s, fits, "primary", workers)
    points = read_points(s, fits)
    targets = recall_targets(s, points)
    outputs = draw_all(s, fits, targets, workers)
    decision, table, omitted = compare(s, NEW, REFERENCE, seeds)
    t = S.load_context(s, "primary")
    names = t.ctx.frames.drop_duplicates("family").sort_values("family")["family_id"].tolist()
    decision = with_family_names(decision, names)
    recalls = family_recalls(s, fits)
    m = family_rows(s, len(names))
    outputs += [write_table(s.layout.scores / "effects.parquet", table),
                write_table(s.layout.scores / "omitted_families.parquet", omitted),
                write_table(s.layout.scores / "family_recalls.parquet", recalls),
                write_table(s.layout.scores / "family_balanced.parquet", balanced_table(recalls)),
                write_table(s.layout.scores / "families.parquet", pd.DataFrame({"family": range(len(names)),
                                                                                "family_id": names})),
                write_table(s.layout.scores / "multiplicities.parquet", pd.DataFrame(m, columns=names))]
    seal = {"cutoffs": {k: r["cutoffs"] for k, r in records.items()}, "recall_targets": targets,
            "science_sha256": science_sha256(s), "protocol": read_json(s.layout.root / "protocol.json")[
                "identity_sha256"], "results": {p.name: sha256_file(p) for p in outputs}}
    content = {"primary": decision, "family_weights": family_weights(recalls, names),
               "without_repeated_views": without_repeats(s, fits), "recall_targets": targets,
               "scored": {k: {x: r[x] for x in ("cutoffs", "checks", "proposals", "maxima_per_frame", "suppressed",
                                                "refinement_status")} for k, r in records.items()},
               "statement": "Developmental result on validation families that earlier rounds have seen. The interval "
                            "describes the choice of material families, given these two trained seeds."}
    write_json(s.layout.root / "decisions.json", content)
    write_json(s.layout.scores / "seal.json", seal | {"decision_sha256": sha256_file(s.layout.root / "decisions.json")})
    write_receipt(s, S.SEAL, "evaluation", [*outputs, s.layout.scores / "seal.json", s.layout.root / "decisions.json"],
                  {"seal_sha256": json_sha256(seal), "action": decision["recommendation"]["action"]})
    return content


# ---------------------------------------------------------------------------------------------------------------------
# All views of the same parents
# ---------------------------------------------------------------------------------------------------------------------


def join_parts(a: SplitTables, ev_a: pd.DataFrame, b: SplitTables, ev_b: pd.DataFrame
               ) -> tuple[SplitTables, pd.DataFrame]:
    """Two scored parts as one, with shifted frame, site and unresolved numbers.

    .. code-block:: python

        t, ev = join_parts(primary, ev1, additional, ev2)
    """
    frames, sites, unclear = len(a.ctx.frames), len(a.ctx.refs), len(a.ctx.labels.unresolved)
    table = pd.concat([a.ctx.frames, b.ctx.frames.assign(frame=b.ctx.frames["frame"] + frames)], ignore_index=True)
    refs = pd.concat([a.ctx.refs, b.ctx.refs.assign(frame=b.ctx.refs["frame"] + frames)], ignore_index=True)
    p = b.ctx.pairs
    pairs = pd.concat([a.ctx.pairs, p.assign(frame=p["frame"] + frames, a=p["a"] + sites, b=p["b"] + sites)],
                      ignore_index=True)
    ref, unresolved = ev_b["ref"].to_numpy(), ev_b["unresolved"].to_numpy()
    ev = pd.concat([ev_a, ev_b.assign(frame=ev_b["frame"] + frames, ref=np.where(ref >= 0, ref + sites, -1),
                                      unresolved=np.where(unresolved >= 0, unresolved + unclear, -1))],
                   ignore_index=True)
    ctx = SC4.Context("all views", None, table, refs, pairs, a.ctx.n_families)
    return SplitTables(ctx, np.concatenate([a.alphas, b.alphas]), None), ev


def expanded_task(job: tuple[Settings, str, int, dict[str, float]]) -> list[dict[str, Any]]:
    """One fit on the primary, the additional and all views of the matched parents (a pool task).

    ``pooled`` weights sites. ``balanced`` averages the recall within a view over the views of a parent, then over the
    parents of a family, then over families, all at the same pooled operating point.

    .. code-block:: python

        expanded_task((s, "Mixed", 0, targets))[0]
    """
    s, arm, seed, targets = job
    e, columns = s.r5["evaluation"], [*EVENT_COLUMNS, "unresolved"]
    first, second = S.load_context(s, "primary"), S.load_context(s, "additional")
    ev1, ev2 = (S.load_events(s, arm, seed, p, columns=columns) for p in ("primary", "additional"))
    sets = {"primary": (first, ev1), "additional": (second, ev2), "all views": join_parts(first, ev1, second, ev2)}
    repeats = repeated_views(s, sets["all views"][0].ctx.frames["child_uuid"].unique())
    rows = []
    for name, (t, ev) in itertools.chain(sets.items(), [("all views without repeats", sets["all views"])]):
        frames = t.ctx.frames
        keep = ~frames["child_uuid"].isin(repeats).to_numpy() if name.endswith("repeats") else np.ones(len(frames),
                                                                                                      bool)
        view, ids = pd.factorize(frames["child_uuid"])
        owner = frames.drop_duplicates("child_uuid").set_index("child_uuid").loc[ids, ["parent_uuid", "family_id"]]
        for kind in ("Z", "F"):
            use = keep & (frames["kind"] == kind).to_numpy()
            if not use.any():
                continue
            c = S.kind_curves(s, t, ev, use, families=view, n_families=len(ids))
            one = np.ones((1, len(ids)), np.int64)
            counts = c.family_counts(float(e["budget"]))
            at = c.at_recall(one, targets[kind], ["bright_fp", "fp", "bright_ref"])
            base = {"arm": arm, "seed": seed, "views": name, "kind": kind, "frames": int(use.sum()),
                    "views_used": int((c.frames > 0).sum()), "families": int(frames.loc[use, "family_id"].nunique())}
            for g in ("weak", "visible_weak", "visible", "bright_ref", "all"):
                total = counts[f"{g}_total"].to_numpy(float)
                recall = np.divide(counts[g], total, out=np.full(len(total), np.nan), where=total > 0)
                own = owner.reset_index(drop=True).assign(recall=np.asarray(recall))
                own = own[np.isfinite(own["recall"])]
                per_parent = own.groupby(["family_id", "parent_uuid"])["recall"].mean()
                per_family = per_parent.groupby("family_id").mean()
                rows.append(base | {"group": g, "sites": int(total.sum()), "pooled": float(np.nansum(counts[g])
                                                                                          / max(total.sum(), 1)),
                                    "balanced": float(per_family.mean()) if len(per_family) else np.nan,
                                    "supported_views": len(own), "supported_families": len(per_family),
                                    "views_without_sites": int(((total == 0) & (c.frames > 0)).sum())})
            rows += [base | {"group": f"{g} at the frozen recall", "pooled": float(at[g][0]), "balanced": np.nan}
                     for g in ("bright_fp", "fp", "bright_ref")]
    return rows


def evaluate_additional(s: Settings, workers: int) -> dict[str, Any]:
    """The other views of the validation parents at frozen cutoffs, after the seal; descriptive only.

    .. code-block:: python

        evaluate_additional(s, 60)["frames"]
    """
    done = receipt(s, "additional", hashes=True)
    if done is not None:
        return done["record"]
    fits, seal = main_fits(s), S.seal_record(s)
    frames = pd.read_parquet(s.layout.references / "additional_frames.parquet", columns=["matched", "frame"])
    outputs, record = [], {"frames": int(frames["matched"].sum()), "unmatched_frames": int((~frames["matched"]).sum())}
    if record["frames"]:
        score_all(s, fits, "additional", workers)
        with decode_pool(len(fits)) as pool:
            rows = [r for part in pool.map(expanded_task, [(s, a, k, seal["recall_targets"]) for a, k in fits])
                    for r in part]
        outputs.append(write_table(s.layout.scores / "expanded.parquet", pd.DataFrame(rows)))
    if record["unmatched_frames"]:
        score_all(s, fits, "additional", workers, matched=False)
    write_receipt(s, "additional", "evaluation", outputs, record)
    return record


__all__ = ["NEW", "PRIMARY", "REFERENCE", "balanced_table", "compare", "draw_all", "draw_task", "effect_table",
           "evaluate_additional", "evaluate_primary", "expanded_task", "family_recalls", "family_rows",
           "family_weights", "input_problems", "join_parts", "load_draws", "paired_effects", "read_points",
           "recall_targets", "repeated_views", "score_all", "score_task", "summary", "without_repeats"]
