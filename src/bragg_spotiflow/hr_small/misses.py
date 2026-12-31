"""Sites and candidates at the real cutoffs: counts at every radius, reasons of misses and paired position errors.

The cutoff of a view belongs to the refined list within 2 px and is used unchanged for the raw positions and for the
stricter radii, so every table compares the same candidates. The tables of the rotated study hold the detailed counts
within 2 px only; those here cover what this study adds.

A site that the raw list misses gets the first reason that holds within 2 px: there is no heatmap maximum, all maxima
were suppressed by better ones, the surviving scores lie below the cutoff, or a listed candidate was matched to another
site.

.. code-block:: python

    rows = missed_rows(t, table, raw_events, refined_events, {"Z": 0.3, "F": 0.2}, 2.0, system="hrformer_s", seed=0)
    rows[0]["missed"] == sum(rows[0][k] for k in REASONS)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from bragg_spotiflow.rotated.tables import scopes
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round5.scoring import SplitTables

REASONS = ("no_maximum", "all_suppressed", "below_cutoff", "competition")
IDENTITY = ("frame", "site", "logit", "anchor_row", "anchor_col", "I", "C", "refinement")


def check_identity(raw: pd.DataFrame, refined: pd.DataFrame) -> None:
    """Refuse two lists that differ in anything but the positions and what the matching made of them.

    Raises
    ------
    RuntimeError
        If candidate, score, rank, brightness anchor, brightness or the state of the flow differ.

    .. code-block:: python

        check_identity(raw_events, refined_events)
    """
    if len(raw) != len(refined):
        raise RuntimeError("the raw and the refined list differ in length")
    wrong = [k for k in IDENTITY if not np.array_equal(raw[k].to_numpy(), refined[k].to_numpy(),
                                                       equal_nan=raw[k].dtype.kind == "f")]
    if wrong:
        raise RuntimeError(f"the raw and the refined list differ in {', '.join(wrong)}")


def _listed(t: SplitTables, ev: pd.DataFrame, cutoffs: Mapping[str, float]) -> pd.DataFrame:
    """Events at or above the cutoff of their view."""
    limit = np.array([cutoffs[k] for k in t.ctx.frames["kind"]])
    return ev[ev["logit"].to_numpy(np.float64) >= limit[ev["frame"].to_numpy()]]


def radius_rows(t: SplitTables, ev: pd.DataFrame, cutoffs: Mapping[str, float], radius: float, **labels: Any
                ) -> list[dict[str, Any]]:
    """Integer counts and rates of the real list at one matching radius, for every view and view and angle.

    ``duplicates`` are false positives in reach of an accepted or unresolved site and are part of ``fp``.

    Raises
    ------
    RuntimeError
        If hits, false positives and ignored detections do not add up to the list.

    .. code-block:: python

        radius_rows(t, ev, {"Z": 0.3, "F": 0.2}, 0.5, system="spotiflow", seed=0)[0]["fp_per_frame"]
    """
    own = _listed(t, ev, cutoffs)
    status, frame, duplicate = own["status"].to_numpy(), own["frame"].to_numpy(), own["duplicate"].to_numpy(bool)
    of_site, rows = t.ctx.refs["frame"].to_numpy(), []
    for scope, use in scopes(t).items():
        here, n, sites = use[frame], int(use.sum()), int(use[of_site].sum())
        tp, fp, ignored = (int((here & (status == k)).sum()) for k in (TP, FP, IGNORED))
        if tp + fp + ignored != int(here.sum()) or (duplicate & (status != FP)).any():
            raise RuntimeError("the outcomes do not add up to the retained candidates")
        row = {**labels, "scope": scope, "radius_px": float(radius), "cutoff": float(cutoffs[scope[0]]), "frames": n,
               "sites": sites, "detections": tp + fp + ignored, "tp": tp, "fp": fp, "fn": sites - tp,
               "ignored": ignored, "duplicates": int((here & duplicate).sum()),
               "precision": tp / (tp + fp) if tp + fp else math.nan, "recall": tp / sites if sites else math.nan,
               "f1": 2 * tp / (tp + fp + sites) if tp + fp + sites else math.nan}
        rows.append(row | {f"{k}_per_frame": row[k] / n if n else math.nan for k in ("tp", "fp", "fn", "ignored",
                                                                                     "duplicates")})
    return rows


def _found_by(t: SplitTables, own: pd.DataFrame) -> np.ndarray:
    """Which sites a real list finds."""
    found = np.zeros(len(t.ctx.refs), bool)
    found[own["ref"].to_numpy()[own["status"].to_numpy() == TP]] = True
    return found


def surroundings(t: SplitTables, table: pd.DataFrame, limit: np.ndarray, radius: float) -> np.ndarray:
    """What the raw positions of all maxima offer every site within ``radius``: ``(sites, 3)`` truth values.

    The columns say whether there is any maximum, any that survived the suppression, and any survivor at or above
    ``limit``, the cutoff of every frame.

    .. code-block:: python

        surroundings(t, table, np.full(n_frames, 0.3), 2.0).mean(axis=0)
    """
    refs, out = t.ctx.refs, np.zeros((len(t.ctx.refs), 3), bool)
    points, sites = table[["raw_row", "raw_col"]].to_numpy(np.float64), refs[["row", "col"]].to_numpy(np.float64)
    kept = table["suppressor_2"].to_numpy() < 0
    strong = kept & (table["score"].to_numpy(np.float64) >= limit[table["frame"].to_numpy()])
    lists = table.groupby("frame", sort=False).indices
    for frame, own in refs.groupby("frame", sort=False).indices.items():
        if frame in lists:
            here = lists[frame]
            near = cdist(sites[own], points[here]) <= radius
            out[own] = np.column_stack([near.any(axis=1), near[:, kept[here]].any(axis=1),
                                        near[:, strong[here]].any(axis=1)])
    return out


def missed_rows(t: SplitTables, table: pd.DataFrame, raw: pd.DataFrame, refined: pd.DataFrame,
                cutoffs: Mapping[str, float], radius: float, **labels: Any) -> list[dict[str, Any]]:
    """Why the raw list misses its sites, and how the flow leads from the raw to the refined count.

    ``table`` holds all maxima, suppressed ones included; ``raw`` and ``refined`` are the matched lists within
    ``radius``.

    Raises
    ------
    RuntimeError
        If the four reasons do not add up to the missed sites, or the gained and lost sites do not explain the change
        of the hits.

    .. code-block:: python

        missed_rows(t, table, raw, refined, cutoffs, 2.0, system="spotiflow", seed=0)[0]["competition"]
    """
    limit = np.array([cutoffs[k] for k in t.ctx.frames["kind"]])
    before, after = (_found_by(t, _listed(t, ev, cutoffs)) for ev in (raw, refined))
    anything, survivor, listed = surroundings(t, table, limit, radius).T
    # The first reason that holds decides; every site has exactly one if it was missed.
    reason = np.select([~anything, ~survivor, ~listed], range(3), 3)
    if (before & ~listed).any():
        raise RuntimeError("a site was found without a listed candidate in reach")
    frame, rows = t.ctx.refs["frame"].to_numpy(), []
    for scope, use in scopes(t).items():
        here = use[frame]
        row = {**labels, "scope": scope, "sites": int(here.sum()), "tp_raw": int((here & before).sum()),
               "missed": int((here & ~before).sum()),
               **{name: int((here & ~before & (reason == k)).sum()) for k, name in enumerate(REASONS)},
               "gained": int((here & ~before & after).sum()), "lost": int((here & before & ~after).sum()),
               "tp_refined": int((here & after).sum())}
        if sum(row[k] for k in REASONS) != row["missed"] or \
                row["tp_refined"] - row["tp_raw"] != row["gained"] - row["lost"]:
            raise RuntimeError(f"the missed sites of {labels} in {scope} do not add up: {row}")
        rows.append(row)
    return rows


def _spread(d: np.ndarray, name: str) -> dict[str, float]:
    """Mean, root mean square, median and 90th percentile of some distances."""
    if not len(d):
        return {f"{name}_{k}_px": math.nan for k in ("mean", "rmse", "median", "p90")}
    return {f"{name}_mean_px": float(d.mean()), f"{name}_rmse_px": float(np.sqrt((d**2).mean())),
            f"{name}_median_px": float(np.median(d)), f"{name}_p90_px": float(np.quantile(d, 0.9))}


def paired_rows(t: SplitTables, raw: pd.DataFrame, refined: pd.DataFrame, cutoffs: Mapping[str, float], radius: float,
                **labels: Any) -> list[dict[str, Any]]:
    """Position errors before and after the flow on identical matches: the same candidate finds the same site.

    .. code-block:: python

        paired_rows(t, raw, refined, cutoffs, 2.0, system="spotiflow", seed=0)[0]["refined_rmse_px"]
    """
    before, after = (_listed(t, ev, cutoffs).sort_values(["frame", "site"], kind="stable") for ev in (raw, refined))
    hits = [(ev["status"].to_numpy() == TP) for ev in (before, after)]
    same = hits[0] & hits[1] & (before["ref"].to_numpy() == after["ref"].to_numpy())
    frame = after["frame"].to_numpy()[same]
    d = [ev["dist"].to_numpy(np.float64)[same] for ev in (before, after)]
    return [{**labels, "scope": scope, "radius_px": float(radius), "matches": int(use[frame].sum()),
             **_spread(d[0][use[frame]], "raw"), **_spread(d[1][use[frame]], "refined")}
            for scope, use in scopes(t).items()]


def residual_rows(t: SplitTables, raw: pd.DataFrame, refined: pd.DataFrame, cutoffs: Mapping[str, float], radius: float,
                  **labels: Any) -> list[dict[str, Any]]:
    """Signed position errors, candidate minus site, in rows and columns: a mean away from zero is a common shift.

    ``matches`` is ``all`` for every match of a list and ``same`` for candidates that find the same site before and
    after the flow, so only the second compares two positions of the same matches.

    .. code-block:: python

        residual_rows(t, raw, refined, cutoffs, 2.0, system="spotiflow", seed=0)[0]["row_mean_px"]
    """
    sites, rows = t.ctx.refs[["row", "col"]].to_numpy(np.float64), []
    lists = [_listed(t, ev, cutoffs).sort_values(["frame", "site"], kind="stable") for ev in (raw, refined)]
    hits = [ev["status"].to_numpy() == TP for ev in lists]
    same = hits[0] & hits[1] & (lists[0]["ref"].to_numpy() == lists[1]["ref"].to_numpy())
    for position, ev, hit in zip(("raw", "refined"), lists, hits, strict=True):
        frame, shift = ev["frame"].to_numpy(), np.full((len(ev), 2), np.nan)
        shift[hit] = ev[["row", "col"]].to_numpy(np.float64)[hit] - sites[ev["ref"].to_numpy()[hit]]
        for name, chosen in (("all", hit), ("same", same)):
            for scope, use in scopes(t).items():
                d = shift[chosen & use[frame]]
                rows.append({**labels, "position": position, "matches": name, "scope": scope,
                             "radius_px": float(radius), "count": len(d), **{
                                 f"{axis}_{k}_px": float(f(d[:, i])) if len(d) else math.nan
                                 for i, axis in enumerate(("row", "col"))
                                 for k, f in (("mean", np.mean), ("median", np.median), ("sd", np.std))}})
    return rows


def reconcile(counts: pd.DataFrame, missed: pd.DataFrame, flow: pd.DataFrame, raw_name: Mapping[str, str]
              ) -> list[str]:
    """Contradictions between the count, miss and flow tables of the same lists; empty if they agree.

    .. code-block:: python

        reconcile(tables["radius_counts"], tables["missed"], tables["flow"], {"spotiflow": "spotiflow-raw"})        # []
    """
    n, out = counts.set_index(["system", "scope", "radius_px"]), []
    for r in flow.to_dict("records"):
        key = f"{r['system']} {r['scope']} {r['radius_px']:g} px"
        raw, new = (n.loc[(k, r["scope"], r["radius_px"])] for k in (raw_name[r["system"]], r["system"]))
        if (raw["tp"], new["tp"]) != (r["found_raw"], r["found_refined"]) or raw["detections"] != new["detections"]:
            out.append(f"{key}: the flow table counts other hits or candidates")
        if new["tp"] - raw["tp"] != r["gained"] - r["lost"]:
            out.append(f"{key}: gained and lost sites do not explain the change")
    for r in missed.to_dict("records"):
        raw = n.loc[(raw_name[r["system"]], r["scope"], 2.0)]
        if (raw["fn"], raw["tp"]) != (r["missed"], r["tp_raw"]):
            out.append(f"{r['system']} {r['scope']}: the reasons cover other missed sites")
    return out


def film_rows(t: SplitTables, lists: Sequence[tuple[bool, pd.DataFrame]], panel: np.ndarray,
              cutoffs: Mapping[str, float], recall: Any, **labels: Any) -> list[dict[str, Any]]:
    """Real counts of the angle diagnostic on its panel, for the true (``exchanged=False``) and the exchanged angle.

    ``recall(ev, use)`` gives the recall at the main budget on the frames in ``use``.

    .. code-block:: python

        film_rows(t, [(False, ev), (True, other)], panel, cutoffs, recall, system="spotiflow", seed=0)
    """
    rows, chosen = [], np.zeros(len(t.ctx.frames), bool)
    chosen[panel] = True
    of_site = t.ctx.refs["frame"].to_numpy()
    for exchanged, ev in lists:
        own = _listed(t, ev, cutoffs)
        status, frame = own["status"].to_numpy(), own["frame"].to_numpy()
        for scope, mask in scopes(t).items():
            use = mask & chosen
            n, sites = int(use.sum()), int(use[of_site].sum())
            tp, fp = (int((use[frame] & (status == k)).sum()) for k in (TP, FP))
            rows.append({**labels, "exchanged": bool(exchanged), "scope": scope, "frames": n, "sites": sites, "tp": tp,
                         "fp": fp, "recall_at_cutoff": tp / sites if sites else math.nan,
                         "fp_per_frame_at_cutoff": fp / n if n else math.nan, "recall_at_budget": recall(ev, use)})
    return rows


__all__ = ["IDENTITY", "REASONS", "check_identity", "film_rows", "missed_rows", "paired_rows", "radius_rows",
           "reconcile", "residual_rows", "surroundings"]
