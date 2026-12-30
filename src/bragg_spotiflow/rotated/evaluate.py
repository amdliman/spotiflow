"""The CPU job after the GPU: scores, frozen choices, paired effects, decisions, recount, manifest and report.

Every step writes a receipt, so a repeated job goes on where the last one stopped. Run 1 chooses the FCU-Net recipe,
the cutoffs and the recall targets on validation; Run 2 reads them from the frozen Run 1 and chooses nothing.

.. code-block:: python

    run_post(load_study(), workers=128)["selected"]
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.rotated import decide as D
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import scorecard as SC
from bragg_spotiflow.rotated import tables as T
from bragg_spotiflow.rotated.guard import authorized
from bragg_spotiflow.rotated.plan import confirmed_systems
from bragg_spotiflow.rotated.prepare import verify_protocol
from bragg_spotiflow.rotated.settings import FITTED, KINDS, Study, finished, receipt, utc, write_receipt
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.predict import maxima_of_maps
from bragg_spotiflow.round7.census import write_table
from bragg_spotiflow.round7.prepare import log_step
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.train import decode_pool

WORSE = {"weak@50": "weak-site recall", "strength@50": "strength-weighted recall", "irap": "IR-AP",
         "bright_fp@recall": "bright FP per frame at equal recall"}
FLOW_SHOWN = ("all@50", "all@50_1px", "all@50_0.5px", "weak@50", "visible@50", "pair_primary@50")
OPEN = {"verdict": "unresolved", "passed": False, "target_size_excluded": False, "primary": None, "guards": {},
        "failed_guards": [], "unresolved_guards": []}


def systems_of(s: Study) -> list[str]:
    """The trained systems of this run in their fixed order.

    .. code-block:: python

        systems_of(s)        # ['spotiflow', 'ordinary', 'diffusion', 'advanced']
    """
    return list(FITTED) if s.mode == "compare" else confirmed_systems(s)


def results_of(s: Study, blocked: bool) -> list[tuple[str, int]]:
    """Every deployed list of this run; FCU-Net counts once, as seed 0. Their raw lists: :func:`.scorecard.lists_of`.

    .. code-block:: python

        results_of(s, blocked=False)[-1]        # ('fcunet', 0)
    """
    return [(k, seed) for k in systems_of(s) for seed in s.seeds] + ([] if blocked else [(D.FCUNET, 0)])


# ---------------------------------------------------------------------------------------------------------------------
# FCU-Net
# ---------------------------------------------------------------------------------------------------------------------


def fcunet_list(s: Study, workers: int) -> dict[str, Any]:
    """Accept the route, extract the maxima and write the list of the chosen recipe beside the other proposals.

    Run 1 scores all six recipes and chooses one. Run 2 computes only that one, and nothing if Run 1 could not judge
    FCU-Net.

    .. code-block:: python

        fcunet_list(s, 128)["recipe"]["score"]
    """
    done = receipt(s, "fcunet-list")
    if done is not None:
        return done["record"]
    with decode_pool(workers) as pool:
        route = F.accept(s, pool)["route"]
        maxima = F.detections(s, workers, pool) if s.mode == "compare" or F.eligible(s) else None
        if maxima is None:
            write_receipt(s, "fcunet-list", "evaluation", [], {"route": route, "recipe": None})
            return {"route": route, "recipe": None}
        t, outputs = T.load_tables(s), []
        if s.mode == "compare":
            maxima = T.measured(s, t, maxima, pool)
            rows = SC.recipe_rows(s, t, maxima, pool)
            outputs.append(write_table(s.layout.scored / "fcunet_recipes.parquet", rows))
            recipe = SC.choose_recipe(s, rows)
        else:
            recipe = choices_of(s)["recipe"]
    path = SC.paths(s, D.FCUNET, 0)["proposals"]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Without the measured brightness, like the proposals of the other systems; the scoring measures it for all.
    atomic_parquet(T.recipe_table(maxima, recipe["score"], recipe["radius_px"]).drop(columns=T.MEASURED,
                                                                                      errors="ignore"), path)
    # One frame at a time on one core, like the decoders of the other systems.
    maps = np.load(s.layout.fcunet / ("maps.npy" if route == "gpu" else "maps_cpu.npy"), mmap_mode="r")
    alphas, times = t.alphas, []
    for i in np.linspace(0, len(maps) - 1, 9).astype(int):
        start = time.perf_counter()
        maxima_of_maps(s, np.array(maps[i:i + 1]), alphas[i:i + 1], None)
        times.append(time.perf_counter() - start)
    record = {"route": route, "recipe": recipe, "decoder_ms": 1e3 * float(np.median(times[1:]))}
    write_receipt(s, "fcunet-list", "evaluation", [*outputs, path], record, after=["fcunet-maxima", "references"])
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Scores and choices
# ---------------------------------------------------------------------------------------------------------------------


def _score_task(job: tuple[Study, str, int, int, dict[str, float] | None]) -> dict[str, Any]:
    s, system, seed, workers, cutoffs = job
    name = fit_name(system, seed)
    source, unit = "fcunet-list" if system == D.FCUNET else f"proposals-{name}", f"scored-{name}"
    done = receipt(s, unit)
    if done is not None:
        return done["record"]
    finished(s, source, hashes=True)
    table = pd.read_parquet(SC.paths(s, system, seed)["proposals"])
    if system != D.FCUNET and table["frame"].max() >= len(pd.read_parquet(s.layout.references /
                                                                         "primary_frames.parquet", columns=["frame"])):
        raise RuntimeError(f"{name} was predicted for other frames")
    with decode_pool(workers) as pool:
        record = SC.score_result(s, system, seed, table, pool, cutoffs)
    outputs = [v for k in SC.lists_of([(system, seed)]) for n, v in SC.paths(s, *k).items()
               if n.startswith("events") or n == "sites"]
    write_receipt(s, unit, "evaluation", outputs, record, after=[source, "references"])
    return record


def score_all(s: Study, results: Sequence[tuple[str, int]], workers: int) -> dict[str, dict[str, Any]]:
    """Score all results side by side, each with its raw list; Run 2 applies the cutoffs of Run 1.

    .. code-block:: python

        score_all(s, results_of(s, False), 128)["ordinary-s0"]["lists"]["ordinary"]["cutoffs"]
    """
    frozen = None if s.mode == "compare" else choices_of(s)["cutoffs"]
    jobs = [(s, k, seed, max(1, workers // len(results)), frozen and frozen[fit_name(k, seed)]) for k, seed in results]
    with decode_pool(len(jobs)) as pool:
        return {fit_name(j[1], j[2]): r for j, r in zip(jobs, pool.map(_score_task, jobs), strict=True)}


def freeze_choices(s: Study, scored: Mapping[str, Mapping[str, Any]], fcunet: Mapping[str, Any]) -> dict[str, Any]:
    """Cutoffs of every list, the common recall of each view and the FCU-Net recipe, all from validation.

    The common recall is the lower of the two refined Spotiflow recalls at 50 counted false positives per frame.

    .. code-block:: python

        freeze_choices(s, scored, fcunet)["targets"]["Z"]
    """
    done = receipt(s, "choices")
    if done is not None:
        return done["record"]
    own = {name: next(iter(r["lists"].values())) for name, r in scored.items()}            # the deployed list is first
    base = [own[fit_name(D.BASE, k)]["recall_at_budget"] for k in s.seeds]
    targets = {k: min(b[k] for b in base) if all(math.isfinite(b[k]) for b in base) else math.nan for k in KINDS}
    record = {"cutoffs": {k: r["cutoffs"] for k, r in own.items()}, "targets": targets, "recipe": fcunet["recipe"],
              "route": fcunet["route"], "source": "validation families of Run 1"}
    write_json(s.layout.scored / "choices.json", record)
    write_receipt(s, "choices", "evaluation", [s.layout.scored / "choices.json"], record,
                  after=[f"scored-{k}" for k in scored])
    return record


def absent_choices(s: Study, choices: Mapping[str, Any]) -> list[str]:
    """What Run 2 would have to choose by itself because Run 1 left it out; it must be empty.

    An infinite cutoff is a choice: the empty list. A recall target may be recorded as undefined, if a Spotiflow list
    of Run 1 never reached the budget; the values at equal recall are then unsupported in both runs.

    .. code-block:: python

        absent_choices(s, choices)        # []
    """
    names = [fit_name(k, seed) for k in FITTED for seed in s.seeds]
    recipe, f = choices.get("recipe"), s.cfg["fcunet"]
    names += [fit_name(D.FCUNET, 0)] if recipe else []
    out = [f"the cutoff of {n} in view {k}" for n in names for k in KINDS
           if math.isnan(float(choices.get("cutoffs", {}).get(n, {}).get(k, math.nan)))]
    out += [f"the recall target of view {k}" for k in KINDS if k not in choices.get("targets", {})]
    known = "recipe" in choices and (recipe is None or (recipe.get("score") in f["scores"]
                                                        and recipe.get("radius_px") in f["radii_px"]))
    return out + ([] if known else ["the FCU-Net recipe"])


def choices_of(s: Study) -> dict[str, Any]:
    """The frozen choices of Run 1, for both runs.

    Raises
    ------
    RuntimeError
        If they changed, or if a cutoff, a recall target or the recipe is missing. Nothing is chosen in their place.

    .. code-block:: python

        choices_of(s)["cutoffs"]["ordinary-s0"]["Z"]
    """
    record = finished(s.first, "choices", hashes=True)["record"]
    if missing := absent_choices(s, record):
        raise RuntimeError(f"Run 1 did not freeze {', '.join(missing)}")
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Effects and decisions
# ---------------------------------------------------------------------------------------------------------------------


def judge(s: Study, draws: Mapping[str, Any], contrasts: Sequence[tuple[str, str]], reason: str = ""
          ) -> dict[tuple[str, str], dict[str, Any]]:
    """The verdict on every contrast. ``reason`` tells why those with FCU-Net get none; their numbers stay.

    Run 1 uses pointwise intervals, Run 2 simultaneous ones for the primary differences of its locked list. Contrasts
    without a verdict take no part in these, so an unusable FCU-Net changes nothing for the learned systems.

    .. code-block:: python

        judge(s, draws, D.CONTRASTS)["ordinary", "spotiflow"]["verdict"]
    """
    rules, least = s.cfg["rules"], float(s.cfg["evaluation"]["min_valid_fraction"])
    primary = f"all@{s.cfg['evaluation']['budget']:g}|ZF"
    known = [c for c in contrasts if c[0] in draws and c[1] in draws]
    arrays = {c: SC.seed_effects(draws, *c, primary) for c in known}
    effects = {c: D.effect(v) for c, v in arrays.items()}
    if s.mode == "confirm":
        effects |= D.simultaneous({c: v for c, v in arrays.items() if not (reason and D.FCUNET in c)}, least)
    out = {}
    for c in contrasts:
        if c not in effects:
            out[c] = OPEN | {"reason": reason}
            continue
        guards = {g: D.effect(SC.seed_effects(draws, *c, f"{g}@50|ZF")) for g in D.GUARDS}
        out[c] = D.verdict(effects[c], guards, rules, least)
        beside = {}
        for quantity, name in WORSE.items():
            if f"{quantity}|ZF" not in draws[c[0]][0] or f"{quantity}|ZF" not in draws[c[1]][0]:
                continue
            e = D.effect(SC.seed_effects(draws, *c, f"{quantity}|ZF"))
            sign = -1.0 if quantity.startswith("bright_fp") else 1.0
            beside[name] = e | {"worse": sign * e["delta"] < 0, "interval_excludes_zero": e["low"] > 0 or e["high"] < 0}
        out[c] |= {"beside": beside, "worsened": [k for k, e in beside.items() if e["worse"]]}
        if reason and D.FCUNET in c:
            out[c] |= {"verdict": "unresolved", "passed": False, "reason": reason}
    return out


def backwards(s: Study, v: Mapping[str, Any]) -> dict[str, Any]:
    """The same comparison judged in the other direction.

    .. code-block:: python

        backwards(s, verdicts["ordinary", "fcunet"])["verdict"]        # FCU-Net against ordinary DETR
    """
    if v["verdict"] == "unresolved":
        return dict(v)
    return D.verdict(D.reverse(v["primary"]), {g: D.reverse(e) for g, e in v["guards"].items()},
                     s.cfg["rules"], float(s.cfg["evaluation"]["min_valid_fraction"]))


def fcunet_reason(s: Study) -> str:
    """Why the comparisons with FCU-Net get no verdict; empty if its input contract holds.

    .. code-block:: python

        fcunet_reason(s)        # ''
    """
    accepted = finished(s.first, "fcunet-acceptance")["record"]
    if accepted["contract_passed"] and not F.eligible(s):
        return "FCU-Net would get wrong probes on the scored frames"
    return "" if accepted["contract_passed"] else "FCU-Net failed " + ", ".join(
        k for k in accepted["failed"] if k not in F.PORT_CHECKS) + " of its input contract on rotated training frames"


def conclude(s: Study, results: Sequence[tuple[str, int]], fcunet: Mapping[str, Any]) -> dict[str, Any]:
    """All effects, the decisions, the scorecard and the tables behind them.

    .. code-block:: python

        conclude(s, results, fcunet)["selected"]
    """
    done = receipt(s, "decisions")
    if done is not None:
        return read_json(s.layout.root / "decisions.json")
    systems = list(dict.fromkeys(k for k, _ in results))
    raw = [D.RAW[k] for k in systems if k in D.RAW]
    draws = {k: SC.load_draws(s, k, s.seeds) for k in (*systems, *raw)}
    contrasts = list(D.CONTRASTS) if s.mode == "compare" else [tuple(c) for c in authorized(s)["locked"]["contrasts"]]
    present = [c for c in contrasts if set(c) <= set(systems)]
    reason, flow = fcunet_reason(s), [c for c in D.FLOW if c[0] in systems]
    verdicts, folder = judge(s, draws, contrasts, reason), s.layout.scored
    scores = {k: float(np.mean([d["all@50|ZF"][0] for d in v])) for k, v in draws.items()}
    source = "latency" if s.mode == "compare" else None
    latency = None
    if source and receipt(s, source) is not None:
        latency = pd.read_parquet(s.layout.accounting / "latency.parquet")
        latency.loc[latency["system"] == D.FCUNET, "decoder_ms"] = fcunet.get("decoder_ms", math.nan)
    card = SC.scorecard(draws, latency, {k: v["name"] for k, v in s.cfg["systems"].items()})
    names = {k: f"{a} - {b}" for k in contrasts for a, b in [k]}
    record: dict[str, Any] = {
        "mode": s.mode, "utc": utc(), "families": int(T.load_tables(s).ctx.n_families), "primary_scores": scores,
        "endpoint": "all-site recall at 50 counted false positives per frame, 2 px; views and then seeds equal",
        "intervals": "paired percentile 95%" if s.mode == "compare" else
        "simultaneous 95% for the primary differences, pointwise for everything else",
        "positions": "after the flow for the learned systems and native for FCU-Net; names ending in -raw are the same "
                     "candidates before the flow",
        "fcunet_reason": reason, "comparisons": {names[c]: v for c, v in verdicts.items()},
        "flow": {a: {q: D.effect(SC.seed_effects(draws, a, b, f"{q}|ZF")) for q in FLOW_SHOWN} for a, b in flow}}
    if s.mode == "compare":
        choice = D.select(verdicts, scores)
        record |= {"selection": choice, "selected": choice["selected"],
                   "confirmation": D.confirmation_sets(choice["selected"], scores, verdicts, not reason)}
    else:
        first = read_json(s.first.layout.root / "decisions.json")
        claims = {tuple(k.split(" - ")): v["verdict"] for k, v in first["comparisons"].items()}
        record |= {"selected": first["selected"], "claims": D.confirmed(claims, verdicts),
                   "note": "the selection of Run 1 stands or stays unconfirmed; no new winner is chosen here"}
    own = record["selected"]
    if (own, D.FCUNET) in verdicts:
        record["selected_against_fcunet"] = {"forward": verdicts[own, D.FCUNET]["verdict"],
                                             "backward": backwards(s, verdicts[own, D.FCUNET])}
    t = T.load_tables(s)
    records = [finished(s, f"scored-{fit_name(*r)}")["record"] for r in results]
    scored = [x for r in records for x in r["lists"].values()]
    pairs = [(k, seed, base) for k, seed in results if k != D.BASE for base in ([seed] if k != D.FCUNET else s.seeds)]
    tables = {
        "scorecard": card, "effects": SC.effect_table(draws, [*present, *flow]), "flow_scorecard": SC.flow_card(draws),
        "flow": pd.DataFrame([x for r in records for x in r["flow"]]),
        "points": pd.concat([pd.read_parquet(SC.paths(s, *r)["points"]) for r in SC.lists_of(results)],
                            ignore_index=True),
        "counts": pd.DataFrame([x for r in scored for x in r["counts"]]),
        "center_errors": pd.DataFrame([x for r in scored for x in r["errors"]]),
        "rescues": pd.DataFrame([x for p in pairs for x in SC.rescue_rows(s, t, *p)]),
        "pair_rescues": pd.DataFrame([x for p in pairs for x in SC.pair_rescue_rows(s, t, *p)])}
    outputs = [write_table(folder / f"{k}.parquet", v) for k, v in tables.items()]
    write_json(s.layout.root / "decisions.json", record)
    write_receipt(s, "decisions", "evaluation", [*outputs, s.layout.root / "decisions.json"],
                  {"selected": own, "verdicts": {k: v["verdict"] for k, v in record["comparisons"].items()}},
                  after=["draws", "fcunet-list", *([source] if latency is not None else [])])
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------------


def run_post(s: Study, workers: int) -> dict[str, Any]:
    """Run every unfinished step after the GPU; the recount must agree before anything is frozen or reported.

    .. code-block:: python

        run_post(load_study(), workers=128)["selected"]
    """
    from bragg_spotiflow.rotated.frozen import freeze, verify_frozen
    from bragg_spotiflow.rotated.recount import verify_run
    from bragg_spotiflow.rotated.report import write_report

    if s.mode == "confirm":
        verify_frozen(s)
    verify_protocol(s)

    def step(name: str, action: Callable[[], Any]) -> Any:
        start = time.time()
        out = action()
        print(f"[{utc()}] {name}: {time.time() - start:.1f} s", flush=True)
        log_step(s, "post", name, round(time.time() - start, 1))
        return out

    fcunet = step("fcunet", lambda: fcunet_list(s, workers))
    results = results_of(s, fcunet["recipe"] is None)
    scored = step("scores", lambda: score_all(s, results, workers))
    choices = step("choices", lambda: freeze_choices(s, scored, fcunet)) if s.mode == "compare" else choices_of(s)

    def draws() -> None:
        if receipt(s, "draws") is None:
            written = SC.draw_all(s, SC.lists_of(results), choices["cutoffs"], choices["targets"], workers)
            write_receipt(s, "draws", "evaluation", written, {"rows": int(s.cfg["evaluation"]["bootstrap"]["draws"])},
                          after=[f"scored-{fit_name(*r)}" for r in results])

    step("resamples", draws)
    record = step("decisions", lambda: conclude(s, results, fcunet))
    step("recount", lambda: verify_run(s, results, workers))
    if s.mode == "compare":
        step("manifest", lambda: freeze(s))
    step("report", lambda: write_report(s, results))
    return record


__all__ = ["FLOW_SHOWN", "absent_choices", "backwards", "choices_of", "conclude", "fcunet_list", "fcunet_reason",
           "freeze_choices", "judge", "results_of", "run_post", "score_all", "systems_of"]
