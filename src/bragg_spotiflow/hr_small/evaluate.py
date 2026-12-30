"""Everything after the GPU: six matched lists, real cutoffs, paired family resamples, effects and the recommendation.

Every system has one candidate table with two positions per candidate. The refined positions are the deployed list; the
raw ones are listed as ``<system>-raw`` and share its cutoffs. Matching, curves, operating points and resamples are the
functions of the rotated study. New here are the three contrasts, the choice between two challengers, the effect of the
flow at fixed cutoffs compared between systems, and a joint interval for the three main contrasts beside the pointwise
one that decides.

.. code-block:: python

    run_post(load_study(), workers=64)["selection"]["recommendation"]
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import misses as X
from bragg_spotiflow.hr_small.prepare import verify_protocol
from bragg_spotiflow.hr_small.settings import (
    BASE,
    CHALLENGERS,
    CONTRASTS,
    KINDS,
    ONE_SEED,
    RAW,
    SEEN,
    SYSTEMS,
    HRStudy,
    finished,
    receipt,
    utc,
    write_receipt,
)
from bragg_spotiflow.hr_small.training import check_fits
from bragg_spotiflow.rotated import decide as D
from bragg_spotiflow.rotated import scorecard as SC
from bragg_spotiflow.rotated import tables as T
from bragg_spotiflow.rotated.positions import view
from bragg_spotiflow.round7.census import write_table
from bragg_spotiflow.round7.prepare import log_step
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.train import decode_pool

# Quantities whose loss is flagged beside a verdict, and the sign of a loss.
BESIDE = {"weak@50": ("weak-site recall", -1), "strength@50": ("strength-weighted recall", -1), "irap": ("IR-AP", -1),
          "bright_fp@recall": ("bright FP per frame at equal recall", 1)}
CARD = {"recall": "all@50", "weak_recall": "weak@50", "visible_recall": "visible@50", "bright_ref_recall":
        "bright_ref@50", "bright_fp": "bright_fp@50", "strength_recall": "strength@50", "pair_recall":
        "pair_primary@50", "precision": "precision@cutoff", "recall_at_cutoff": "all@cutoff", "f1": "f1@cutoff",
        "count_ap": "ap", "ir_ap": "irap", "fp_at_recall": "fp@recall", "bright_fp_at_recall": "bright_fp@recall"}
FLOW_CARD = SC.FLOW_CARD | {"recall_at_cutoff_1px": "all@cutoff_1px", "recall_at_cutoff_0.5px": "all@cutoff_0.5px"}
FEW = ("all", "weak", "visible", "pair_primary")                 # groups also read at the cutoff of the stricter radii
ENDS = {"": 2.0, "_1px": 1.0, "_0.5px": 0.5}                     # ending of a quantity and its matching radius


def lists_of() -> list[str]:
    """The six scored lists: refined first, then raw.

    .. code-block:: python

        lists_of()[3]        # 'spotiflow-raw'
    """
    return [*SYSTEMS, *RAW.values()]


def difference(draws: Mapping[str, Mapping[str, np.ndarray]], new: str, reference: str, quantity: str) -> np.ndarray:
    """``new - reference`` over the family rows, both views counting equally.

    .. code-block:: python

        difference(draws, "hrformer_s", "spotiflow", "all@50")[0]
    """
    return SC.difference(draws, new, reference, f"{quantity}|ZF")


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------


def score_system(s: HRStudy, system: str, table: pd.DataFrame, pool: Executor | None) -> dict[str, Any]:
    """Score both positions of the candidates of one system at all radii; the cutoffs come from the refined list.

    .. code-block:: python

        score_system(s, "hrformer_s", pd.read_parquet(path), pool)["cutoffs"]["Z"]
    """
    t, e, seed, raw_name = T.load_tables(s), s.cfg["evaluation"], s.seed, RAW[system]
    table = T.measured(s, t, table, pool)
    record, refined = SC.score_list(s, t, system, seed, table, pool, None)
    cutoffs, match = record["cutoffs"], float(e["match_px"])
    before, raw = SC.score_list(s, t, raw_name, seed, view(table, "raw"), pool, cutoffs)
    label = {"seed": int(seed)}
    out: dict[str, Any] = {"cutoffs": cutoffs, "lists": {system: record, raw_name: before}, "flow": [],
                           "radius_counts": [], "paired_errors": []}
    for r in e["radii_px"]:
        X.check_identity(raw[r], refined[r])
        out["flow"] += T.flow_rows(t, raw[r], refined[r], cutoffs, float(r), e["pair_main_px"], system=system, **label)
        out["paired_errors"] += X.paired_rows(t, raw[r], refined[r], cutoffs, float(r), system=system, **label)
        for name, ev in ((system, refined[r]), (raw_name, raw[r])):
            out["radius_counts"] += X.radius_rows(t, ev, cutoffs, float(r), system=name, **label)
    out["missed"] = X.missed_rows(t, table, raw[match], refined[match], cutoffs, match, system=system, **label)
    out["film"] = film_effects(s, t, system, cutoffs, pool)
    return out


def film_effects(s: HRStudy, t: Any, system: str, cutoffs: Mapping[str, float], pool: Executor | None
                 ) -> list[dict[str, Any]]:
    """The angle diagnostic: the frozen panel scored with the true and with the exchanged angle at the same cutoffs.

    .. code-block:: python

        film_effects(s, t, "hrformer_s", cutoffs, pool)[0]["recall_at_cutoff"]
    """
    name, one = fit_name(system, s.seed), np.ones((1, t.ctx.n_families))
    finished(s, f"film-{name}", hashes=True)
    # The panel is stored in the order of its selection; the matching needs the candidates frame by frame.
    both = pd.read_parquet(s.layout.proposals / f"{name}_film.parquet").sort_values("frame", kind="stable")
    panel = pd.read_parquet(s.layout.manifest / "film.parquet")["frame"].to_numpy(np.int64)
    lists = [(k, T.match_list(s, t, T.measured(s, t, both[both["exchanged"] == k].drop(
        columns=["shown_mrad", "exchanged"]).reset_index(drop=True), pool), 2.0, pool)) for k in (False, True)]

    def recall(ev: pd.DataFrame, use: np.ndarray) -> float:
        return float(T.Ranked.build(s, t, ev, use).at_budget(one, float(s.cfg["evaluation"]["budget"]), ["all"])[
            "all"][0])

    return X.film_rows(t, lists, panel, cutoffs, recall, system=system, seed=int(s.seed))


def _score_task(job: tuple[HRStudy, str, int]) -> dict[str, Any]:
    """Score one system in a process of its own, unless its receipt holds."""
    s, system, workers = job
    name = fit_name(system, s.seed)
    done = receipt(s, f"scored-{name}")
    if done is not None:
        return done["record"]
    finished(s, f"proposals-{name}", hashes=True)
    table = pd.read_parquet(SC.paths(s, system, s.seed)["proposals"])
    frames = pd.read_parquet(s.layout.references / "primary_frames.parquet", columns=["frame"])
    if len(table) and table["frame"].max() >= len(frames):
        raise RuntimeError(f"{name} was predicted for other frames")
    with decode_pool(workers) as pool:
        record = score_system(s, system, table, pool)
    outputs = [v for k in (system, RAW[system]) for n, v in SC.paths(s, k, s.seed).items()
               if n.startswith("events") or n == "sites"]
    write_receipt(s, f"scored-{name}", "hr-evaluation", outputs, record,
                  after=[f"proposals-{name}", f"film-{name}", "references"])
    return record


def score_all(s: HRStudy, workers: int) -> dict[str, dict[str, Any]]:
    """Score the three systems side by side.

    .. code-block:: python

        score_all(s, 64)["hrvmamba_s"]["cutoffs"]
    """
    jobs = [(s, k, max(1, workers // len(SYSTEMS))) for k in SYSTEMS]
    with decode_pool(len(jobs)) as pool:
        return dict(zip(SYSTEMS, pool.map(_score_task, jobs), strict=True))


def freeze_choices(s: HRStudy, scored: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The cutoffs of every system and the common recall of each view, both from the refined lists within 2 px.

    The common recall is that of the new U-Net at 50 counted false positives per frame.

    .. code-block:: python

        freeze_choices(s, scored)["targets"]["Z"]
    """
    done = receipt(s, "choices")
    if done is not None:
        return done["record"]
    record = {"cutoffs": {fit_name(k, s.seed): v["cutoffs"] for k, v in scored.items()},
              "targets": scored[BASE]["lists"][BASE]["recall_at_budget"], "source": "refined validation lists, 2 px"}
    write_json(s.layout.scored / "choices.json", record)
    write_receipt(s, "choices", "hr-evaluation", [s.layout.scored / "choices.json"], record,
                  after=[f"scored-{fit_name(k, s.seed)}" for k in SYSTEMS])
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Resamples
# ---------------------------------------------------------------------------------------------------------------------


def draw_task(job: tuple[HRStudy, str, int, str, float, float]
              ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], pd.DataFrame | None]:
    """The resampled quantities of the rotated study, recall at the real cutoff within 1 and 0.5 px, and the curve of
    the visible sites.

    .. code-block:: python

        draw_task((s, "hrformer_s-raw", 0, "Z", 0.3, 0.41))[0]["all@cutoff_1px|Z"][0]
    """
    out, rows, curve = SC.draw_task(job)
    s, system, seed, scope, cutoff, _ = job
    t = T.load_tables(s)
    m, use = SC.family_rows(s, t.ctx.n_families), T.scopes(t)[scope]
    if curve is not None:
        # The published curves lack the visible sites; they are read after the same score blocks.
        c = T.Ranked.build(s, t, pd.read_parquet(SC.paths(s, system, seed)["events"], columns=SC.EVENTS), use).c
        blocks = np.searchsorted(-c.scores, -curve["score"].to_numpy(np.float64), side="right")
        whole = np.ones((len(blocks), t.ctx.n_families), np.int64)
        curve = curve.assign(visible=c._values(whole, blocks, ["visible"])["visible"])
    for end, radius in ENDS.items():
        if end:
            ev = pd.read_parquet(SC.paths(s, system, seed)[f"events{end}"], columns=SC.EVENTS)
            found = T.Ranked.build(s, t, ev, use, radius).at_cutoff(m, cutoff)
            out |= {f"{k}@cutoff{end}|{scope}": np.asarray(found[k], np.float64) for k in FEW}
    return out, rows, curve


def draw_all(s: HRStudy, choices: Mapping[str, Any], workers: int) -> list[Path]:
    """Compute and save the family resamples, points and curves of the six lists in all scopes.

    .. code-block:: python

        draw_all(s, freeze_choices(s, scored), 64)
    """
    owner, names = {v: k for k, v in RAW.items()}, list(T.scopes(T.load_tables(s)))
    # The large scopes come first, so that no worker starts one at the end.
    jobs = sorted(((s, k, s.seed, scope, float(choices["cutoffs"][fit_name(owner.get(k, k), s.seed)][scope[0]]),
                    float(choices["targets"][scope[0]])) for k in lists_of() for scope in names),
                  key=lambda j: len(j[3]))
    with decode_pool(min(workers, len(jobs))) as pool:
        parts = list(pool.map(draw_task, jobs))
    written = []
    for system in lists_of():
        own, p = [x for j, x in zip(jobs, parts, strict=True) if j[1] == system], SC.paths(s, system, s.seed)
        p["draws"].parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p["draws"], **{k: v for x, _, _ in own for k, v in x.items()})
        write_table(p["points"], pd.DataFrame([r for _, rows, _ in own for r in rows]))
        write_table(p["curves"], pd.concat([c for _, _, c in own if c is not None], ignore_index=True))
        written += [p["draws"], p["points"], p["curves"]]
    return written


# ---------------------------------------------------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------------------------------------------------


def judge(s: HRStudy, draws: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict[str, Any]]:
    """The practical rule on the three contrasts, with the quantities beside it that got worse.

    .. code-block:: python

        judge(s, draws)["hrformer_s - spotiflow"]["verdict"]
    """
    least, out = float(s.cfg["evaluation"]["min_valid_fraction"]), {}
    for new, reference in CONTRASTS:
        v = D.verdict(D.effect(difference(draws, new, reference, "all@50")),
                      {g: D.effect(difference(draws, new, reference, f"{g}@50")) for g in D.GUARDS}, s.cfg["rules"],
                      least)
        beside = {}
        for quantity, (name, bad) in BESIDE.items():
            if all(f"{quantity}|ZF" in draws[k] for k in (new, reference)):
                e = D.effect(difference(draws, new, reference, quantity))
                beside[name] = e | {"worse": bool(bad * e["delta"] > 0),
                                    "interval_excludes_zero": bool(e["low"] > 0 or e["high"] < 0)}
        out[f"{new} - {reference}"] = v | {"beside": beside, "worsened": [k for k, e in beside.items() if e["worse"]]}
    return out


def joint(s: HRStudy, draws: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict[str, Any]]:
    """Joint 95% intervals of the three main contrasts, and whether each direction survives them.

    A sensitivity check beside the pointwise intervals, which alone enter the rule.

    .. code-block:: python

        joint(s, draws)["hrvmamba_s - spotiflow"]["direction_holds"]
    """
    arrays = {f"{a} - {b}": difference(draws, a, b, "all@50") for a, b in CONTRASTS}
    found = D.simultaneous(arrays, float(s.cfg["evaluation"]["min_valid_fraction"]))
    out = {}
    for k, e in found.items():
        pointwise = e["pointwise_low"] > 0 or e["pointwise_high"] < 0
        out[k] = e | {"pointwise_excludes_zero": bool(pointwise), "joint_excludes_zero": bool(
            e["low"] > 0 or e["high"] < 0)}
        out[k]["direction_holds"] = bool(pointwise and out[k]["joint_excludes_zero"] and e["jointly_supported"])
    return out


def select(s: HRStudy, verdicts: Mapping[str, Mapping[str, Any]], scores: Mapping[str, float],
           latency: Mapping[str, float]) -> dict[str, Any]:
    """The recommendation: the U-Net unless a challenger passes against it, then the direct contrast in both directions.

    ``viable`` holds every system that may be used. If both challengers pass and neither beats the other by the rule,
    both stay viable and ``recommendation`` is ``None``; ``deployment`` then prefers the lower median time per frame
    with decoding, or stays ``None`` on a tie. ``numerical_leader`` decides nothing.

    .. code-block:: python

        select(s, verdicts, {"spotiflow": 0.41, "hrformer_s": 0.44, "hrvmamba_s": 0.45}, {"hrformer_s": 60.0})
    """
    passed = [k for k in CHALLENGERS if verdicts[f"{k} - {BASE}"]["passed"]]
    old, new = CHALLENGERS
    direct = verdicts[f"{new} - {old}"]
    # The other direction of the same comparison: interval ends change places and signs.
    back = direct["verdict"] if direct["verdict"] == "unresolved" else D.verdict(
        D.reverse(direct["primary"]), {g: D.reverse(e) for g, e in direct["guards"].items()}, s.cfg["rules"],
        float(s.cfg["evaluation"]["min_valid_fraction"]))["verdict"]
    reason = "no challenger meets the four conditions against the U-Net"
    viable = passed or [BASE]
    if len(passed) == 1:
        reason = f"only {passed[0]} meets the four conditions against the U-Net"
    elif passed:
        winner = new if direct["passed"] else old if back == "useful gain" else None
        viable = [winner] if winner else passed
        reason = f"both challengers qualify, and {winner} has a useful gain over the other" if winner else \
            "both challengers qualify, and neither has a clear practical advantage over the other"
    times = {k: float(latency.get(k, math.nan)) for k in viable}
    known = len(viable) == 1 or all(map(math.isfinite, times.values()))
    fastest = [k for k in viable if len(viable) == 1 or times[k] == min(times.values())] if known else []
    finite = {k: v for k, v in scores.items() if math.isfinite(v)}
    return {"recommendation": viable[0] if len(viable) == 1 else None, "viable": viable, "reason": reason,
            "replace_unet": viable != [BASE], "deployment": fastest[0] if len(fastest) == 1 else None,
            "deployment_ms_per_frame": times, "direct": {"forward": direct["verdict"], "backward": back},
            "unresolved": [k for k, v in verdicts.items() if v["verdict"] == "unresolved"],
            "numerical_leader": max(finite, key=finite.get) if finite else None}


# ---------------------------------------------------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------------------------------------------------


def scorecard(s: HRStudy, draws: Mapping[str, Mapping[str, np.ndarray]], latency: pd.DataFrame) -> pd.DataFrame:
    """One row per system with the mean of both views, NaN where one view has no support, and the times per frame.

    .. code-block:: python

        scorecard(s, draws, latency)[["system", "recall", "bright_fp"]]
    """
    rows = []
    for system in SYSTEMS:
        row = {"system": system, "name": s.cfg["systems"][system]["name"]}
        row |= {k: float(draws[system].get(f"{q}|ZF", [math.nan])[0]) for k, q in CARD.items()}
        for r in latency[latency["system"] == system].to_dict("records"):
            row |= {f"{k}_batch{int(r['batch'])}": float(r[k]) for k in (
                "network_median_ms", "network_p90_ms", "with_decoding_median_ms", "with_decoding_p90_ms")}
        rows.append(row)
    return pd.DataFrame(rows)


def flow_scorecard(draws: Mapping[str, Mapping[str, np.ndarray]]) -> pd.DataFrame:
    """Every main value of each system before and after the flow with its paired interval.

    .. code-block:: python

        flow_scorecard(draws).query("quantity == 'recall_at_cutoff_0.5px'")
    """
    rows = []
    for system, raw in RAW.items():
        for name, quantity in FLOW_CARD.items():
            e = D.effect(difference(draws, system, raw, quantity))
            rows.append({"system": system, "quantity": name, "raw": float(draws[raw][f"{quantity}|ZF"][0]),
                         "refined": float(draws[system][f"{quantity}|ZF"][0]),
                         **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}})
    return pd.DataFrame(rows)


def flow_gains(draws: Mapping[str, Mapping[str, np.ndarray]]) -> pd.DataFrame:
    """The recall gained by the flow, compared between systems in the same resamples.

    ``point`` is ``cutoff`` for the same candidates at both positions, the effect of moving them, or ``50`` for equal
    false positives, where the two lists may have different lengths.

    .. code-block:: python

        flow_gains(draws).query("point == 'cutoff' and radius_px == 1")[["new", "reference", "delta", "low", "high"]]
    """
    rows = []
    for new, reference in CONTRASTS:
        for point in ("cutoff", "50"):
            for end, radius in ENDS.items():
                a, b = (difference(draws, k, RAW[k], f"all@{point}{end}") for k in (new, reference))
                e = D.effect(a - b)
                rows.append({"new": new, "reference": reference, "point": point, "radius_px": radius,
                             "gain_new": float(a[0]), "gain_reference": float(b[0]),
                             **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}})
    return pd.DataFrame(rows)


def conclude(s: HRStudy, scored: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """All effects, the recommendation and the tables behind them.

    Raises
    ------
    RuntimeError
        If the three fits were not matched, or the count, miss and flow tables contradict each other.

    .. code-block:: python

        conclude(s, scored)["selection"]
    """
    done = receipt(s, "decisions")
    if done is not None:
        return read_json(s.layout.root / "decisions.json")
    wrong = check_fits({k: read_json(s.layout.fit_dir(k, s.seed) / "done.json") for k in SYSTEMS})
    if wrong:
        raise RuntimeError("; ".join(wrong))
    draws, seed = {k: SC.load_draws(s, k, s.seed) for k in lists_of()}, s.seed
    latency = pd.read_parquet(s.layout.accounting / "latency.parquet")
    single = latency[latency["batch"] == 1].set_index("system")["with_decoding_median_ms"].to_dict()
    verdicts, t = judge(s, draws), T.load_tables(s)
    # A view without support leaves its mean undefined, so the score is undefined as well.
    scores = {k: float(draws[k]["all@50|ZF"][0]) for k in SYSTEMS}
    lists = [x for r in scored.values() for x in r["lists"].values()]
    pairs = [(a, b) for a, b in CONTRASTS] + [(k, RAW[k]) for k in SYSTEMS]
    tables = {
        "scorecard": scorecard(s, draws, latency), "flow_scorecard": flow_scorecard(draws),
        "flow_gains": flow_gains(draws), "effects": SC.effect_table(draws, pairs),
        "points": pd.concat([pd.read_parquet(SC.paths(s, k, seed)["points"]) for k in lists_of()], ignore_index=True),
        "counts": pd.DataFrame([x for r in lists for x in r["counts"]]),
        "center_errors": pd.DataFrame([x for r in lists for x in r["errors"]]),
        **{k: pd.DataFrame([x for r in scored.values() for x in r[k]]) for k in (
            "flow", "radius_counts", "paired_errors", "missed", "film")},
        "rescues": pd.DataFrame([x for k in CHALLENGERS for x in SC.rescue_rows(s, t, k, seed)]),
        "pair_rescues": pd.DataFrame([x for k in CHALLENGERS for x in SC.pair_rescue_rows(s, t, k, seed)])}
    if problems := X.reconcile(tables["radius_counts"], tables["missed"], tables["flow"], RAW):
        raise RuntimeError("; ".join(problems[:5]))
    gains, moved = tables["flow_scorecard"].set_index(["system", "quantity"]), tables["flow_gains"]
    record: dict[str, Any] = {
        "utc": utc(), "families": int(t.ctx.n_families), "primary_scores": scores,
        "endpoint": "recall of all accepted sites within 2 px at the refined positions, at 50 counted false positives "
                    "per frame; both views count equally",
        "intervals": "paired percentile 95% over whole material families", "scope": ONE_SEED, "data": SEEN,
        "comparisons": verdicts, "joint_intervals": joint(s, draws),
        "flow": {k: {q: gains.loc[(k, q)].to_dict() for q in FLOW_CARD} for k in SYSTEMS},
        "flow_gains": moved.to_dict("records"), "selection": select(s, verdicts, scores, single)}
    outputs = [write_table(s.layout.scored / f"{k}.parquet", v) for k, v in tables.items()]
    write_json(s.layout.root / "decisions.json", record)
    write_receipt(s, "decisions", "hr-evaluation", [*outputs, s.layout.root / "decisions.json"],
                  {"selection": record["selection"], "verdicts": {k: v["verdict"] for k, v in verdicts.items()}},
                  after=["draws", "latency"])
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------------


def freeze(s: HRStudy) -> dict[str, Any]:
    """Hashes of weights, calibration, cutoffs and results, for a confirmation that only the PI could authorize later.

    Written after the independent recount agreed. It opens nothing and permits nothing.

    .. code-block:: python

        freeze(s)["fits"]["hrformer_s"]
    """
    done = receipt(s, "frozen")
    if done is not None:
        return done["record"]
    finished(s, "recount")
    fits = {k: read_json(s.layout.fit_dir(k, s.seed) / "done.json") for k in SYSTEMS}
    choices = finished(s, "choices")["record"]
    record = {"experiment_id": s.cfg["experiment_id"], "utc": utc(),
              "protocol": read_json(s.layout.root / "protocol.json")["identity_sha256"],
              "fits": {k: {"checkpoint": r["checkpoint"], "state_sha256": r["final"]["state_sha256"],
                           "passes": r["passes"], "policy": r["policy"]} for k, r in fits.items()},
              "cutoffs": choices["cutoffs"], "recall_targets": choices["targets"],
              "files": {str(p.relative_to(s.layout.root)): sha256_file(p) for p in (
                  s.layout.root / "decisions.json", s.layout.root / "recount.json",
                  *sorted((s.layout.root / "calibration").glob("*.json")),
                  *(SC.paths(s, k, s.seed)["proposals"] for k in SYSTEMS))},
              "test_access": "none: this study cannot open test, reserved head or withheld families"}
    write_json(s.layout.root / "frozen.json", record)
    write_receipt(s, "frozen", "hr-evaluation", [s.layout.root / "frozen.json"], record, after=["recount"])
    return record


def run_post(s: HRStudy, workers: int) -> dict[str, Any]:
    """Run every unfinished step after the GPU; the recount must agree before anything is frozen or reported.

    .. code-block:: python

        run_post(load_study(), workers=64)["selection"]
    """
    from bragg_spotiflow.hr_small.recount import verify_run
    from bragg_spotiflow.hr_small.report import write_report

    verify_protocol(s)

    def step(name: str, action: Callable[[], Any]) -> Any:
        start = time.time()
        out = action()
        print(f"[{utc()}] {name}: {time.time() - start:.1f} s", flush=True)
        log_step(s, "post", name, round(time.time() - start, 1))
        return out

    scored = step("scores", lambda: score_all(s, workers))
    choices = step("choices", lambda: freeze_choices(s, scored))

    def draws() -> None:
        if receipt(s, "draws") is None:
            written = draw_all(s, choices, workers)
            write_receipt(s, "draws", "hr-evaluation", written, {"rows": int(
                s.cfg["evaluation"]["bootstrap"]["draws"])}, after=["choices"])

    step("resamples", draws)
    record = step("decisions", lambda: conclude(s, scored))
    step("recount", lambda: verify_run(s, workers))
    step("freeze", lambda: freeze(s))
    step("report", lambda: write_report(s))
    return record


def names_of(s: HRStudy, keys: Sequence[str] = SYSTEMS) -> dict[str, str]:
    """Display names, also of the raw lists.

    .. code-block:: python

        names_of(s, lists_of())["spotiflow-raw"]        # 'Spotiflow U-Net, raw'
    """
    owner = {v: k for k, v in RAW.items()}
    return {k: s.cfg["systems"][owner.get(k, k)]["name"] + (", raw" if k in owner else "") for k in keys}


__all__ = ["CARD", "ENDS", "FLOW_CARD", "KINDS", "conclude", "difference", "draw_all", "draw_task", "film_effects",
           "flow_gains", "flow_scorecard", "freeze", "freeze_choices", "joint", "judge", "lists_of", "names_of",
           "run_post", "score_all", "score_system", "scorecard", "select"]
