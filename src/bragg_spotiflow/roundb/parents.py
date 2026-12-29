"""What Round B takes from Round A: reference arm, verified checkpoints, supported routes and the number of queries.

Nothing here is a free choice. A missing or stale Round A record raises, and a comparison whose route Round A does not
support is refused unless the PI's reason for running it anyway is given; that reason becomes part of the plan.

.. code-block:: python

    plan = resolve(b, ["context"])
    plan["reference"]["arm"], plan["queries"]["value"]
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.a8.training_cache import LabelCache
from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.census import ANGLES
from bragg_spotiflow.round7.controls import ceiling
from bragg_spotiflow.round7.prepare import verify_protocol
from bragg_spotiflow.round7.settings import KINDS, fit_name
from bragg_spotiflow.roundb.settings import RoundB, receipt, write_receipt


class NotReady(RuntimeError):
    """Round A has not produced what this step needs, or does not support it."""


def choose_queries(counts: Mapping[str, np.ndarray], options: Sequence[int], least: float, spare: int
                   ) -> dict[str, Any]:
    """The smallest number of queries that leaves room for all sites and ``spare`` false positives in every group.

    ``counts`` maps a group of frames to its sites per frame. ``value`` is ``None`` if no option is large enough.

    .. code-block:: python

        choose_queries({"Z 1": np.array([400, 900])}, [900, 1300], 0.99, 50)["value"]        # 1300
    """
    table = [{"queries": int(q), "worst_ceiling": min(ceiling(n, q, q - spare)["ceiling"] for n in counts.values()),
              "worst_overflow": max(ceiling(n, q, q - spare)["overflow"] for n in counts.values())}
             for q in sorted(options)]
    good = [r["queries"] for r in table if r["worst_ceiling"] >= least]
    return {"value": good[0] if good else None, "least": least, "spare": spare, "options": table}


def training_counts(b: RoundB) -> dict[str, np.ndarray]:
    """Sites per retained detector-training frame of Round A for every view and angle.

    .. code-block:: python

        training_counts(b)["Z 4"].max()
    """
    a, frames = b.a, pd.read_parquet(b.a.layout.manifest / "train.parquet")
    cache = LabelCache(a.layout.root / "cache" / "train")
    n = np.diff(np.asarray(cache.array("peak_offsets")))
    if b.cfg["set"]["capacity"]["target"] == "accepted and unresolved":
        n = n + np.diff(np.asarray(cache.array("unresolved_offsets")))
    kind, angle = frames["kind"].to_numpy(), frames["alpha_mrad"].to_numpy()
    return {f"{k} {x}": n[(kind == k) & (angle == x)] for k, x in itertools.product(KINDS, ANGLES)}


def query_count(b: RoundB) -> dict[str, Any]:
    """The number of queries from the configuration, or from the capacity rule on Round A's training frames.

    .. code-block:: python

        query_count(b)["value"]
    """
    c, rule = b.cfg["set"], b.cfg["set"]["capacity"]
    out = choose_queries(training_counts(b), b.a.r7["diagnostics"]["queries"], float(rule["ceiling"]),
                         int(rule["spare"]))
    if c["queries"] == "auto":
        return out | {"source": "capacity rule"}
    # A fixed number is still judged, so that a forced truncation is visible in the plan.
    fixed = choose_queries(training_counts(b), [int(c["queries"])], float(rule["ceiling"]), int(rule["spare"]))
    return fixed | {"value": int(c["queries"]), "source": "configuration", "meets_rule": fixed["value"] is not None,
                    "rule_would_choose": out["value"]}


def reference_state(b: RoundB, arm: str) -> dict[str, Any]:
    """Verified checkpoints of the reference arm: the final pass and the parent of the bright-error comparison.

    Raises
    ------
    NotReady
        If a fit has no valid receipt or a file changed.

    .. code-block:: python

        reference_state(b, "Original")["Original-s0"]["pass-4.pt"][:12]
    """
    out = {}
    for seed in b.seeds:
        name, folder = fit_name(arm, seed), b.a.layout.fit_dir(arm, seed)
        if S7.receipt(b.a, f"fit-{name}", hashes=True) is None:
            raise NotReady(f"Round A fit {name} is missing, stale or changed")
        done = read_json(folder / "done.json")
        out[name] = {f"pass-{j}.pt": sha256_file(folder / f"pass-{j}.pt")
                     for j in sorted({int(b.cfg["bright"]["parent_pass"]), int(done["passes"])})}
        out[name] |= {"passes": int(done["passes"]), "updates_per_pass": int(done["updates_per_pass"])}
    return out


def route_status(b: RoundB, branches: Mapping[str, Any], stage: str) -> dict[str, Any]:
    """Status and reason of the Round A route behind a stage.

    .. code-block:: python

        route_status(b, branches, "ranking")["status"]        # 'supported', 'unsupported' or 'unresolved'
    """
    row = next(r for r in branches["routes"] if r["route"] == b.cfg["stages"][stage])
    return {k: row[k] for k in ("route", "status", "reason", "primary_benefit")}


def suggested(b: RoundB) -> list[str]:
    """The stage of the single next comparison that Round A recommends, or nothing.

    .. code-block:: python

        suggested(b)        # ['context']
    """
    path = b.a.layout.root / "branches.json"
    if S7.receipt(b.a, "branches", hashes=True) is None:
        raise NotReady("Round A has not written its routes yet")
    route = read_json(path)["next_comparison"]["route"]
    return [k for k, v in b.cfg["stages"].items() if v == route and k != "diffusion"]


def resolve(b: RoundB, stages: Sequence[str], approval: str = "", save: bool = True) -> dict[str, Any]:
    """Check Round A, settle everything that depends on it and, with ``save``, write ``plan.json``.

    Raises
    ------
    NotReady
        If Round A is unfinished, a requested route is not supported and no ``approval`` is given, or a set detector
        has no feasible number of queries.

    .. code-block:: python

        resolve(b, ["ranking", "refine"])["reference"]["arm"]
    """
    unknown = set(stages) - set(b.cfg["stages"])
    if unknown or not stages:
        raise ValueError(f"unknown or no stages: {sorted(unknown)}; choose from {list(b.cfg['stages'])}")
    a, path = b.a, b.root / "plan.json"
    protocol = verify_protocol(a)
    for name in ("verified", "branches"):
        if S7.receipt(a, name) is None:
            raise NotReady(f"Round A is not finished: its receipt '{name}' is missing or stale")
    branches = read_json(a.layout.root / "branches.json")
    arm = branches["reference"]["arm"]
    status = {k: route_status(b, branches, k) for k in stages}
    refused = [f"{k} ({v['status']}: {v['reason']})" for k, v in status.items() if v["status"] != "supported"]
    if refused and not approval:
        raise NotReady("Round A does not support " + "; ".join(refused))
    identity = {"round7_protocol": protocol["identity_sha256"], "reference_arm": arm,
                "checkpoints": reference_state(b, arm), "queries": query_count(b)}
    if {"set", "diffusion"} & set(stages) and identity["queries"]["value"] is None:
        raise NotReady("no tabulated number of queries covers the dense frames; a set detector is infeasible")
    plan = {"identity": identity, "identity_sha256": json_sha256(identity), "reference": branches["reference"],
            "queries": identity["queries"], "routes": {r["route"]: r["status"] for r in branches["routes"]},
            "requested": {}}
    if path.is_file():
        old = read_json(path)
        if old["identity_sha256"] != plan["identity_sha256"] and any(b.s.layout.fits.glob("*/*/fit.json")):
            raise NotReady("fits exist under another plan; a changed plan needs its own experiment_id")
        plan["requested"] = old["requested"]
    plan["requested"] |= {k: v | {"approval": approval} for k, v in status.items()}
    if save:
        write_json(path, plan)
        write_receipt(b, "plan", "parents", [path])
    return plan


def load_plan(b: RoundB) -> dict[str, Any]:
    """The resolved plan; raises if it does not exist or the configuration changed since.

    .. code-block:: python

        load_plan(b)["queries"]["value"]
    """
    if receipt(b, "plan", hashes=True) is None:
        raise NotReady("the plan is missing or stale; resolve Round A first")
    return read_json(b.root / "plan.json")


__all__ = ["NotReady", "choose_queries", "load_plan", "query_count", "reference_state", "resolve", "route_status",
           "suggested", "training_counts"]
