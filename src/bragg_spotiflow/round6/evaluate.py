"""The CPU job after the lock: test labels, scoring of every fit, the paired family bootstrap and the decision.

Every fit and split is one independent task. Nothing is selected here: fits, cutoffs, the common recall, metrics and
decision rules come from the lock.

.. code-block:: python

    lock = verify_lock(s)
    score_all(s, lock, 6)
    analyze(s, lock, 6)["decision"]["verdict"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.round4.evaluate import open_test_labels
from bragg_spotiflow.round4.froc import interval
from bragg_spotiflow.round5.evaluate import common_sites, effect, transitions
from bragg_spotiflow.round6 import scoring as S
from bragg_spotiflow.round6.settings import Settings, fit_name, load_settings, receipt, write_receipt
from bragg_spotiflow.train import decode_pool

FIRST, SECOND = "MS16", "MS4"            # every effect is FIRST minus SECOND
PRIMARY, AP, WEAK, WEAK_4 = "pair_primary@50", "ap", "weak@50", "weak@50_4"


def score_fit(job: tuple[str, str, int, str, str]) -> str:
    """Score one fit on one split completely (a pool task); finished work is kept.

    On test the inference must have been made under the present lock.

    .. code-block:: python

        score_fit((str(s.config_path), "MS16", 0, "test", lock_sha))
    """
    config, system, seed, split, sha = job
    s = load_settings(config)
    name, unit = fit_name(system, seed), f"scored-{fit_name(system, seed)}-{split}"
    done = receipt(s, unit)
    if done is not None and done["record"]["lock"] == sha:
        return unit
    if split == "test":
        inference = receipt(s, f"proposals-{name}-test", hashes=True)
        if inference is None or inference["record"]["lock"] != sha:
            raise RuntimeError(f"test inference of {name} is missing or was made under another lock")
    content = read_json(s.layout.lock_path)["content"]
    t = S.context(s, split)
    if split == "test" or receipt(s, f"events-{name}-validation") is None:
        S.score_events(s, system, seed, t)
    S.score_details(s, system, seed, t, content["cutoffs"][name], float(content["common_recall"]))
    outputs = [p for p in sorted(S.result_folder(s, system, seed, split).iterdir())
               if p.suffix in (".json", ".csv", ".parquet", ".npz")]
    write_receipt(s, unit, "evaluation", outputs, {"system": system, "seed": seed, "split": split, "lock": sha})
    return unit


def score_all(s: Settings, lock: Mapping[str, Any], workers: int) -> list[str]:
    """Score every locked fit on test and validation, test first because those tasks are the longest.

    .. code-block:: python

        score_all(s, verify_lock(s), 6)
    """
    sha, config = lock["content_sha256"], str(s.config_path)
    # The measured classes of all references are made once, before the tasks that share them start.
    with decode_pool(int(s.r6["resources"]["cpu_cpus"]) // 2) as pool:
        S.context(s, "test", pool)
    done = []
    with decode_pool(workers) as pool:
        for unit in pool.map(score_fit, [(config, n, k, split, sha) for split in ("test", "validation")
                                         for n, k in lock["content"]["fits"]]):
            print(f"  {unit}", flush=True)
            done.append(unit)
    return done


# ---------------------------------------------------------------------------------------------------------------------
# Paired comparison
# ---------------------------------------------------------------------------------------------------------------------


def paired_task(job: tuple[str, int, str]) -> dict[str, Any]:
    """Sites, pairs and detections of both systems of one seed side by side (a pool task).

    Both lists are cut at 50 counted FP per frame of the split. ``sums`` holds, per family, what the bootstrap of the
    localization on common sites needs.

    .. code-block:: python

        paired_task((str(s.config_path), 0, "test"))["pairs"]
    """
    config, seed, split = job
    s = load_settings(config)
    t = S.context(s, split)
    refs, n, within = t.ctx.refs, t.ctx.n_families, s.r5["evaluation"]["localization_px"]
    folders = [S.result_folder(s, name, seed, split) for name in (FIRST, SECOND)]
    cutoffs = [read_json(f / "summary.json")["equal_fp_cutoff"]["threshold"] for f in folders]
    columns, found = [], []
    for folder, cutoff in zip(folders, cutoffs, strict=True):
        d = pd.read_parquet(folder / "distances.parquet")
        d = d[d["logit"] >= cutoff]
        full = np.full((len(refs), 2), np.nan)
        full[d["ref"].to_numpy()] = d[["before", "after"]].to_numpy()
        columns.append(full)
        found.append(full[:, 1])
    common = np.isfinite(found[0]) & np.isfinite(found[1])
    family = t.ctx.frames["family"].to_numpy()[refs["frame"].to_numpy()]
    angle = refs["alpha_mrad"].to_numpy()
    rows, sums = [], {"n": np.bincount(family[common], minlength=n).astype(np.float64)}
    for name, d in zip((FIRST, SECOND), columns, strict=True):
        for k, when in enumerate(("before", "after")):
            for scope in ("all", *s.r5["angles"]):
                use = common if scope == "all" else common & (angle == scope)
                rows.append({"system": name, "scope": str(scope), "position": when,
                             **S.distance_summary(d[use, k], within)})
            value = d[common, k]
            for key, v in {"sum": value, "square": value**2, **{f"within_{r:g}px": value <= r for r in within}}.items():
                sums[f"{name}_{when}_{key}"] = np.bincount(family[common], weights=v.astype(np.float64), minlength=n)
    a, b = (pd.read_parquet(f / "pairs.parquet") for f in folders)
    low, high = s.r5["evaluation"]["pair_primary_px"]
    table = pd.DataFrame({
        "alpha": t.alphas[a["frame"].to_numpy()].astype(int), "separation_bin": a["bin"],
        "primary": (a["separation_px"] >= low) & (a["separation_px"] < high), f"stage_{FIRST}": a["stage"],
        f"stage_{SECOND}": b["stage"], "pairs": 1}).groupby(
        ["alpha", "separation_bin", "primary", f"stage_{FIRST}", f"stage_{SECOND}"], as_index=False).sum()
    events = [pd.read_parquet(f / "events.parquet") for f in folders]
    keys = {"seed": seed, "split": split}
    return {"sums": sums, "seed": seed, "localization": pd.DataFrame(rows).assign(**keys),
            "pairs": table.assign(**keys), "sites": common_sites(t, *found).assign(**keys),
            "detections": transitions(t, *events, *cutoffs, False).assign(**keys)}


def common_draws(sums: Mapping[str, np.ndarray], m: np.ndarray, within: Sequence[float]) -> dict[str, list[np.ndarray]]:
    """Mean and RMS error and fractions within some distances on common sites, per draw, for both systems.

    .. code-block:: python

        common_draws(sums, multiplicity, [0.5])["mean_px_after"][0]
    """
    count = m @ sums["n"]
    out = {}
    for when in ("before", "after"):
        for key, name in (("sum", "mean_px"), ("square", "rmse_px"), *((f"within_{r:g}px",) * 2 for r in within)):
            values = []
            for system in (FIRST, SECOND):
                v = np.divide(m @ sums[f"{system}_{when}_{key}"], count, out=np.full(len(m), np.nan), where=count > 0)
                values.append(np.sqrt(v) if key == "square" else v)
            out[f"{name}_{when}"] = values
    return out


def load_draws(s: Settings, system: str, seed: int, split: str) -> dict[str, np.ndarray]:
    """Saved draws of a fit; row 0 is the point estimate."""
    with np.load(S.result_folder(s, system, seed, split) / "draws.npz") as z:
        return {k: z[k] for k in z.files}


def decide(rules: Mapping[str, float], primary: Mapping[str, Any], ap: Mapping[str, Any], weak: Mapping[str, Any],
           weak_4mrad: Mapping[str, Any], full_schedule: bool, min_valid: float) -> dict[str, Any]:
    """The prespecified verdict from the effects (MS16 minus MS4), each with ``delta, low, high, seeds, valid, draws``.

    ``unsupported``: the endpoint is undefined or fewer than ``min_valid`` of its draws are valid. ``adoption
    supported``: all conditions on the full schedule. ``favorable, exploratory``: all of them on a shorter one.
    ``failed safeguards``: the primary conditions hold, a safeguard does not. ``gain excluded``: the upper bound is
    below the gain. ``mixed seeds``: the seeds disagree in sign. ``inconclusive``: anything else.

    .. code-block:: python

        decide(s.r6["rules"], primary, ap, weak, weak4, True, 0.99)["verdict"]
    """
    gain, slack = float(rules["pair_gain"]), -float(rules["safeguard"])
    effects = {"primary": primary, "ap": ap, "weak recall": weak}

    def usable(e: Mapping[str, Any]) -> bool:
        return all(math.isfinite(v) for v in (e["delta"], e["low"], e["high"], *e["seeds"])) \
            and e["valid"] >= min_valid * e["draws"] and e["draws"] > 0

    conditions = {
        f"mean gain of at least {gain:+.3f}": primary["delta"] >= gain,
        "every seed favorable": all(v > 0 for v in primary["seeds"]), "lower bound above zero": primary["low"] > 0,
        f"AP lower bound of at least {slack:+.3f}": ap["low"] >= slack,
        f"weak-recall lower bound of at least {slack:+.3f}": weak["low"] >= slack}
    checks = list(conditions.values())
    broken = [k for k, e in effects.items() if not usable(e)]
    signs = {math.copysign(1, v) for v in primary["seeds"] if v != 0} if "primary" not in broken else set()
    if broken:
        verdict = "unsupported"
    elif all(checks):
        verdict = "adoption supported" if full_schedule else "favorable, exploratory"
    elif all(checks[:3]):
        verdict = "failed safeguards"
    elif primary["high"] < gain:
        verdict = "gain excluded"
    elif len(signs) > 1:
        verdict = "mixed seeds"
    else:
        verdict = "inconclusive"
    drop = float(weak_4mrad["delta"])
    return {"verdict": verdict, "adopt": verdict == "adoption supported", "exploratory": not full_schedule,
            "conditions": {k: bool(v) for k, v in conditions.items()}, "unusable": broken,
            "alert_4mrad_weak_recall": {"delta": drop, "raised": bool(drop < -float(rules["alert_4mrad"]))}}


def analyze(s: Settings, lock: Mapping[str, Any], workers: int) -> dict[str, Any]:
    """All paired effects with their intervals, the decision, and the paired tables; writes ``statistics/``.

    Per-seed differences are averaged inside each draw. Intervals describe the choice of material families, given the
    trained seeds.

    .. code-block:: python

        analyze(s, verify_lock(s), 6)["effects"]["pair_primary@50"]["low"]
    """
    content, out, e = lock["content"], s.layout.statistics, s.r5["evaluation"]
    out.mkdir(parents=True, exist_ok=True)
    seeds = content["seeds"]
    with decode_pool(workers) as pool:
        parts = {split: list(pool.map(paired_task, [(str(s.config_path), k, split) for k in seeds]))
                 for split in ("test", "validation")}
    rows, effects = [], {}
    for split in ("test", "validation"):
        first, second = ([load_draws(s, name, k, split) for k in seeds] for name in (FIRST, SECOND))
        table = {key: effect([d[key] for d in first], [d[key] for d in second]) for key in first[0]}
        n = len(parts[split][0]["sums"]["n"])
        b = e["bootstrap"]
        m = np.vstack([np.ones((1, n)), bootstrap_multiplicity(n, int(b["draws"]), int(b["seed"]))])
        common = [common_draws(p["sums"], m, e["localization_px"]) for p in parts[split]]
        table |= {f"common_{key}": effect([c[key][0] for c in common], [c[key][1] for c in common])
                  for key in common[0]}
        for system, own in ((FIRST, first), (SECOND, second)):
            # Seed means of each system with their own family interval.
            for key in own[0]:
                mean = np.stack([d[key] for d in own]).mean(axis=0)
                rows.append({"split": split, "quantity": key, "kind": "value", "system": system, "estimate":
                             float(mean[0]), **interval(mean[1:]), **{f"seed{k}": float(d[key][0])
                                                                      for k, d in zip(seeds, own, strict=True)}})
        rows += [{"split": split, "quantity": key, "kind": "difference", "system": f"{FIRST} - {SECOND}",
                  "estimate": v["delta"], **{k: v[k] for k in ("low", "high", "valid", "draws")},
                  **{f"seed{k}": x for k, x in zip(seeds, v["seeds"], strict=True)}} for key, v in table.items()]
        effects[split] = table
    pd.DataFrame(rows).to_csv(out / "effects.csv", index=False)
    for name in ("localization", "pairs", "sites", "detections"):
        pd.concat([p[name] for split in parts for p in parts[split]], ignore_index=True).to_csv(
            out / f"paired_{name}.csv", index=False)
    test = effects["test"]
    decision = decide(content["rules"], test[PRIMARY], test[AP], test[WEAK], test[WEAK_4], content["full_schedule"],
                      float(e["min_valid_fraction"]))
    transfer = {}
    low, high = e["fp_band"]
    for name, seed in content["fits"]:
        summary = read_json(S.result_folder(s, name, seed, "test") / "summary.json")
        fp = float(summary["frozen"][f"{e['budget']:g}"]["summary"]["fp_per_frame"])
        transfer[fit_name(name, seed)] = {"fp_per_frame": fp, "outside_band": not low <= fp <= high}
    record = {"lock": lock["content_sha256"], "decision": decision, "effects": {
        k: test[k] for k in (PRIMARY, AP, WEAK, WEAK_4, "all@50", "strong_quarter@50", "visible@50", "bright_fp@recall",
                             "bright_fp@cut", "bright_ref@recall", "fp@recall", "unsupported_fp@recall",
                             "common_mean_px_after")}, "transferred_cutoff": transfer,
        "interval": "95 % percentile interval over whole-family resampling, conditional on the trained seeds"}
    write_json(out / "analysis.json", record)
    write_receipt(s, "analysis", "evaluation", [out / f for f in (
        "analysis.json", "effects.csv", *(f"paired_{n}.csv" for n in ("localization", "pairs", "sites",
                                                                      "detections")))], {
        "lock": lock["content_sha256"]})
    return record


__all__ = ["analyze", "common_draws", "decide", "open_test_labels", "paired_task", "score_all", "score_fit"]
