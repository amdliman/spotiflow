"""Paired evaluation of Round B arms with the scorers, families, budgets and decision rules of Round 7.

Every arm ends as a proposal table on the primary panel: one per fit, from new inference or from the frozen proposals
with another score or center. The tables are matched again, ranked for U, Z and F and compared with the Round A fit of
the same seed, with the same family draws. Only the primary panel is used; the additional views stay with Round A.

The common recall targets are those that Round 7 sealed from its Original fits. They serve every arm, also with another
reference, and a target that an arm does not reach is reported instead of a value.

Beyond Round 7 there are three quantities:

- ``coverage@equal``: weak sites with a candidate of their own when both arms may keep only as many candidates per
  frame as the shorter list has. More candidates alone cannot raise it.
- ``p90`` and ``median``: center errors of the same detection-site pairs before and after a refinement.
- the interaction ``(D3 - D2) - (D1 - D0)``.

and three descriptive tables without influence on a decision: all site groups per view and angle with their numbers of
sites and families, at the threshold of the angle and at the one of the whole view; operating points of every arm; and
how often false positives line up with the image axes.

.. code-block:: python

    evaluate_stage(b, plan, "context", workers=60)["comparisons"][0]["recommendation"]
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round4.froc import FP, TP
from bragg_spotiflow.round5.lattice import _distance, fit_lattice, node_distance  # diagnosis of finished results only
from bragg_spotiflow.round5.scoring import SplitTables
from bragg_spotiflow.round7 import decisions as D
from bragg_spotiflow.round7 import evaluate as E7
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.census import write_table
from bragg_spotiflow.round7.diagnostics import by_frame, chunked, cover, prefix_cutoffs
from bragg_spotiflow.round7.predict import proposals_path
from bragg_spotiflow.round7.settings import KINDS, fit_name
from bragg_spotiflow.roundb.settings import RoundB, receipt, write_receipt
from bragg_spotiflow.roundb.training import stage_arms
from bragg_spotiflow.train import decode_pool

REFERENCE = "reference"
# (new, compared with); the first line of a stage is its declared primary comparison, see `role_of` for the others.
COMPARISONS = {
    "context": (("attention", "conv"), ("attention", REFERENCE), ("conv", REFERENCE)),
    "ranking": (("R3", "R1"), ("R3", REFERENCE), ("R1", REFERENCE)),
    "bright": (("targeted", REFERENCE), ("targeted", "shuffled"), ("shuffled", REFERENCE)),
    "set": (("D1", "D0"), ("D1", REFERENCE), ("D0", REFERENCE)),
    "diffusion": (("D3", "D1"), ("D3", "D2"), ("D2", "D0"), ("D3", REFERENCE), ("D2", REFERENCE)),
    "refine": (("offset", REFERENCE), ("flow_l1", REFERENCE), ("flow_chord", REFERENCE), ("flow_geodesic", REFERENCE),
               ("flow_l1", "offset"), ("flow_chord", "flow_l1"), ("flow_geodesic", "flow_l1"),
               ("flow_geodesic", "flow_chord"), ("flow_geodesic", "offset")),
}
BENEFIT = {"weak": ("weak@50", "difference"), "pair": ("pair_primary@50", "difference"),
           "bright": ("bright_fp@recall", "reduction"), "localization": ("median", "reduction")}
COVERED = "coverage@equal"
NEEDS_COVERAGE = ("context", "set", "diffusion")
ERROR_BIN, ERROR_TOP = 0.005, 4.0                      # px; two centers of a pair can part by at most 2 + 2 px
SITES = ("weak", "visible", "visible_weak", "below_cutoff_weak", "undefined_weak", "bright_ref")
OWN = ("below_cutoff_weak", "undefined_weak")          # weak sites of low and of not measurable contrast
SHOWN = (*(f"{g}@50" for g in SITES), "all@50", "all@50_1px", "weak@50_1px", "bright_fp@50", "bright_fp@recall",
         "median", "p90")
TARGETS = "Round 7 seal: per view, the lower all-site recall of the two Original fits at 50 false positives per frame"
AXIS_REACH_PX, AXIS_DEG = 20.0, 5.0


# ---------------------------------------------------------------------------------------------------------------------
# Tables and matching
# ---------------------------------------------------------------------------------------------------------------------


def reference_table(b: RoundB, plan: Mapping[str, Any], seed: int, hashes: bool = False) -> pd.DataFrame:
    """The proposals of the reference fit that Round A saved for the primary panel, unchanged.

    .. code-block:: python

        reference_table(b, plan, 0)["score"]
    """
    arm = plan["reference"]["arm"]
    if S7.receipt(b.a, f"proposals-{fit_name(arm, seed)}-primary", hashes=hashes) is None:
        raise RuntimeError(f"the proposals of {fit_name(arm, seed)} are missing or changed")
    return pd.read_parquet(proposals_path(b.a, arm, seed, "primary"))


def score_arm(job: tuple[RoundB, str, int, int]) -> dict[str, Any]:
    """Match one arm at 2 and 1 px and write its events and ranked points (a pool task with workers of its own).

    .. code-block:: python

        score_arm((b, "attention", 0, 8))["maxima_per_frame"]
    """
    b, arm, seed, workers = job
    unit, name, groups = f"scored-{fit_name(arm, seed)}", fit_name(arm, seed), None
    done = receipt(b, unit)
    if done is not None:
        return done["record"]
    if receipt(b, f"proposals-{name}", hashes=True) is None:
        raise RuntimeError(f"the proposals of {name} are missing or changed")
    e, t = b.s.r5["evaluation"], S.load_context(b.s, "primary")
    paths, points, counts, checks = S.result_paths(b.s, arm, seed, "primary"), [], [], {}
    with decode_pool(workers) as pool:
        table = pd.read_parquet(proposals_path(b.s, arm, seed, "primary"))
        if len(table) and table["frame"].max() >= len(t.ctx.frames):
            raise RuntimeError(f"{name} holds frames beyond the primary panel")
        # Intensities come from the arrays of Round A, so this step reads them through its settings.
        table = S.measured_table(b.a, t, table, pool).assign(lattice_px=np.float32(np.nan))
        for radius in (float(e["match_radius_px"]), float(e["sensitivity_match_px"])):
            main = radius == e["match_radius_px"]
            ev = S.match_fit(b.s, t, table, radius, pool)
            groups = groups or S.strata(t)
            checks[f"{radius:g}px"] = S.check_events(t, ev)
            write_table(paths["events" if main else "events_1px"], ev)
            for scope, use in S.scopes(t).items():
                kind, _, angle = scope.partition("_")
                own = groups if main and not angle else {k: groups[k] for k in OWN}
                c = S.kind_curves(b.s, t, ev, use, radius, own)
                points += S.point_rows(c, e["fp_marks"], arm=arm, seed=seed, kind=kind, angle=angle or "all",
                                       radius_px=radius)
                if main and scope == "pooled":
                    cutoff = c.thresholds([float(e["budget"])])[f"{float(e['budget']):g}"]["threshold"]
                    counts = S.cutoff_rows(t, ev, cutoff, cutoff_from="pooled", arm=arm, seed=seed)
    outputs = [paths["events"], paths["events_1px"], write_table(paths["points"], pd.DataFrame(points)),
               write_table(paths["counts"], pd.DataFrame(counts))]
    record = {"arm": arm, "seed": seed, "checks": checks, "proposals": len(table),
              "maxima_per_frame": len(table) / len(t.ctx.frames), "suppressed": int((table["suppressor_2"] >= 0).sum()),
              "refinement_status": {str(k): int(v) for k, v in table["status"].value_counts().items()}}
    write_receipt(b, unit, "evaluation", outputs, record, after=[f"proposals-{name}"])
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Coverage with equally long lists
# ---------------------------------------------------------------------------------------------------------------------


def _pair_coverage(jobs: list[tuple[Any, ...]], radius: float) -> list[tuple[int, int]]:
    out = []
    for refs, weak, first, second in jobs:
        k = min(len(first), len(second))
        out.append(tuple(int(cover(refs, p[:k], weak, [radius])[0, 3]) if k else 0 for p in (first, second)))
    return out


def ranked_points(table: pd.DataFrame, n: int) -> list[np.ndarray]:
    """Surviving centers of every frame, best score first.

    .. code-block:: python

        ranked_points(table, 10)[0].shape
    """
    kept = table[table["suppressor_2"].to_numpy() < 0]
    kept = kept.iloc[np.lexsort((kept["site"], -kept["score"].to_numpy(np.float64), kept["frame"]))]
    return [x for (x,) in by_frame([kept[["row", "col"]].to_numpy(np.float64)], kept["frame"].to_numpy(), n)]


def coverage_pair(t: SplitTables, new: pd.DataFrame, old: pd.DataFrame, m: np.ndarray, radius: float, pool: Any
                  ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Share of weak sites with a candidate of their own for two lists cut to equal length in every frame.

    Weak sites are assigned one to one among themselves, the optimistic bound of Round 7. The values follow the family
    draws ``m`` and carry the names of the other bootstrapped quantities.

    .. code-block:: python

        coverage_pair(t, attention, conv, m, 2.0, pool)[0]["coverage@equal|Z"][0]
    """
    refs, n = t.ctx.refs, len(t.ctx.frames)
    own = by_frame([refs[["row", "col"]].to_numpy(np.float64), refs["weak"].to_numpy(bool)], refs["frame"].to_numpy(),
                   n)
    lists = ranked_points(new, n), ranked_points(old, n)
    jobs = [(rc, weak, lists[0][i], lists[1][i]) for i, (rc, weak) in enumerate(own)]
    found = np.array(chunked(pool, _pair_coverage, jobs, radius=radius), np.int64).reshape(-1, 2)
    weak = np.array([int(w.sum()) for _, w in own])
    family, families = t.ctx.frames["family"].to_numpy(), t.ctx.n_families
    out: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] = {}, {}
    for scope, use in S.scopes(t).items():
        if scope == "pooled":
            continue
        total = np.bincount(family[use], weak[use], families)
        for side, values in zip(out, found.T, strict=True):
            side[f"{COVERED}|{scope}"] = share(m @ np.bincount(family[use], values[use], families), m @ total)
            side[f"families:coverage|{scope}"] = total > 0
    return out


def share(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """``part / whole``, NaN where there is nothing.

    .. code-block:: python

        share(np.array([1.0, 0.0]), np.array([2.0, 0.0]))        # [0.5, nan]
    """
    return np.divide(part, whole, out=np.full(len(whole), np.nan), where=whole > 0)


# ---------------------------------------------------------------------------------------------------------------------
# Center errors of the same pairs
# ---------------------------------------------------------------------------------------------------------------------


def error_draws(t: SplitTables, baseline: pd.DataFrame, tables: Mapping[str, pd.DataFrame], m: np.ndarray
                ) -> dict[str, dict[str, np.ndarray]]:
    """Median and 90th percentile of the center error for every family draw, for the pairs that the baseline matched.

    ``baseline`` are the matched events of the unrefined detections within 2 px. Each table must hold the same
    candidates; its centers are compared with the site of the baseline match, also where a correction made another
    match possible. So no arm can improve by losing its difficult pairs.

    .. code-block:: python

        error_draws(t, events, {"offset": table}, m)["offset"]["p90|Z"][0]
    """
    hit = baseline[baseline["status"].to_numpy() == TP]
    frame, site = hit["frame"].to_numpy(), t.ctx.refs[["row", "col"]].to_numpy(np.float64)[hit["ref"].to_numpy()]
    family, kind = t.ctx.frames["family"].to_numpy()[frame], t.ctx.frames["kind"].to_numpy()[frame]
    bins, families = round(ERROR_TOP / ERROR_BIN), t.ctx.n_families
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, table in tables.items():
        row = np.searchsorted(table["frame"].to_numpy(), frame) + hit["site"].to_numpy()
        if not np.array_equal(table["site"].to_numpy()[row], hit["site"].to_numpy()):
            raise RuntimeError(f"{name} holds other candidates than the baseline")
        error = np.hypot(*(table[["row", "col"]].to_numpy(np.float64)[row] - site).T)
        level = np.minimum((error / ERROR_BIN).astype(np.int64), bins - 1)
        out[name] = {}
        for k in KINDS:
            use = kind == k
            counts = np.bincount(family[use] * bins + level[use], minlength=families * bins).reshape(families, bins)
            total = (m @ counts).cumsum(axis=1)
            for label, q in (("median", 0.5), ("p90", 0.9)):
                at = (total < q * total[:, -1:]).sum(axis=1)
                out[name][f"{label}|{k}"] = np.where(total[:, -1] > 0, (at + 0.5) * ERROR_BIN, np.nan)
            out[name] |= {f"families:{label}|{k}": counts.sum(axis=1) > 0 for label in ("median", "p90")}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Descriptions: views and angles, operating points, axes
# ---------------------------------------------------------------------------------------------------------------------


def listed(b: RoundB, ev: pd.DataFrame, points: pd.DataFrame, kind: np.ndarray) -> np.ndarray:
    """Which events lie above the one threshold of their view that keeps at most 50 false positives per frame.

    .. code-block:: python

        listed(b, events, points, t.ctx.frames["kind"].to_numpy()).sum()
    """
    e = b.a.r5["evaluation"]
    cutoffs = prefix_cutoffs(points, float(e["budget"]), float(e["match_radius_px"]))
    return ev["logit"].to_numpy(np.float64) >= np.array([cutoffs[k] for k in kind])[ev["frame"].to_numpy()]


def view_rows(b: RoundB, t: SplitTables, ev: pd.DataFrame, points: pd.DataFrame, arm: str, seed: int) -> pd.DataFrame:
    """Recall of every site group and false positives per frame, for each view and each view and angle.

    ``value`` belongs to 50 false positives per frame among exactly these frames. ``shared`` uses the one threshold of
    the whole view, so an angle gets the false positives that this threshold gives it. ``total`` counts sites, or frames
    for the two rates.

    .. code-block:: python

        view_rows(b, t, events, points, "attention", 0).query("group == 'visible_weak' and angle == '4'")
    """
    e, refs, kind = b.a.r5["evaluation"], t.ctx.refs, t.ctx.frames["kind"].to_numpy()
    on, frame, status = listed(b, ev, points, kind), ev["frame"].to_numpy(), ev["status"].to_numpy()
    wrong, hit, site_frame = on & (status == FP), np.zeros(len(refs), bool), refs["frame"].to_numpy()
    hit[ev["ref"].to_numpy()[on & (status == TP)]] = True
    errors = {"fp": wrong, "bright_fp": wrong & ev["bright"].to_numpy(bool)}
    p = points[(points["fp_per_frame"] == e["budget"]) & (points["radius_px"] == e["match_radius_px"])]
    p, rows = p.set_index(["kind", "angle", "group"]), []
    for scope, use in S.scopes(t).items():
        if scope == "pooled":
            continue
        view, _, angle = scope.partition("_")
        for g in (*SITES, *errors):
            q = p.loc[(view, angle or "all", g)]
            if g in errors:
                found, whole = errors[g] & use[frame], int(use.sum())
            else:
                member = use[site_frame] & refs[g].to_numpy(bool)
                found, whole = member & hit, int(member.sum())
            rows.append({"arm": arm, "seed": seed, "kind": view, "angle": angle or "all", "group": g, "total": whole,
                         "families": int(q["families"]), "value": float(q["value"]),
                         "shared": found.sum() / whole if whole else np.nan})
    return pd.DataFrame(rows)


def axis_share(points: np.ndarray, frame: np.ndarray, frames: int) -> float:
    """Share of points whose nearest neighbor within 20 px lies within 5 degrees of an image row or column.

    Random directions give 10 / 90. It describes finished detections; no model, target or decision uses it.

    .. code-block:: python

        axis_share(np.array([[0, 0], [0, 7], [0, 14], [0, 21], [0, 28]]), np.zeros(5, int), 1)        # 1.0
    """
    order = np.argsort(frame, kind="stable")
    good = total = 0
    for (own,) in by_frame([points[order]], frame[order], frames):
        if len(own) < 5:
            continue
        distance, nearest = cKDTree(own).query(own, 2)
        step = (own[nearest[:, 1]] - own)[distance[:, 1] < AXIS_REACH_PX]
        angle = np.degrees(np.arctan2(step[:, 0], step[:, 1])) % 90.0
        good, total = good + int((np.minimum(angle, 90.0 - angle) <= AXIS_DEG).sum()), total + len(step)
    return good / total if total else float("nan")


def describe_arm(job: tuple[RoundB, str, int, bool]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """:func:`view_rows` of one fit and the axis shares of its errors on F views (a pool task).

    The last entry says whether the fit is the reference of Round A.

    .. code-block:: python

        describe_arm((b, "Mixed", 0, True))[1]["false_positives"]
    """
    b, arm, seed, old = job
    s, t = b.a if old else b.s, S.load_context(b.s, "primary")
    kind = t.ctx.frames["kind"].to_numpy()
    ev = S.load_events(s, arm, seed, "primary", columns=["frame", "site", "logit", "status", "ref", "bright"])
    points = pd.read_parquet(S.result_paths(s, arm, seed, "primary")["points"])
    table = pd.read_parquet(proposals_path(s, arm, seed, "primary"), columns=["frame", "site", "row", "col"])
    frame, refs = ev["frame"].to_numpy(), t.ctx.refs
    wrong = listed(b, ev, points, kind) & (ev["status"].to_numpy() == FP) & (kind[frame] == "F")
    at = np.searchsorted(table["frame"].to_numpy(), frame[wrong]) + ev["site"].to_numpy()[wrong]
    here = kind[refs["frame"].to_numpy()] == "F"
    axes = {"arm": REFERENCE if old else arm, "seed": seed, "false_positives": axis_share(
        table[["row", "col"]].to_numpy(np.float64)[at], frame[wrong], len(kind)), "a8_sites": axis_share(
        refs.loc[here, ["row", "col"]].to_numpy(np.float64), refs["frame"].to_numpy()[here], len(kind))}
    return view_rows(b, t, ev, points, axes["arm"], seed), axes


def operating_points(draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]]) -> list[dict[str, Any]]:
    """Values of every arm for U and for the mean of Z and F, one list entry per seed; ``None`` where undefined.

    .. code-block:: python

        operating_points(draws)[0]["bright_fp@recall"]
    """
    rows = []
    for (arm, own), (scope, members) in itertools.product(draws.items(), {"U": ("U",), "ZF": ("Z", "F")}.items()):
        rows.append({"arm": arm, "scope": scope})
        for q in SHOWN:
            if f"{q}|{members[0]}" in own[0]:
                mean = [float(np.mean([d[f"{q}|{x}"][0] for x in members])) for d in own]
                rows[-1][q] = [v if np.isfinite(v) else None for v in mean]
    return rows


def recall_record(targets: Mapping[str, float], draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
                  seeds: Sequence[int]) -> dict[str, Any]:
    """The common recall targets, where they come from, and which fits never reach them.

    .. code-block:: python

        recall_record(targets, draws, [0, 1])["not_reached"]        # []
    """
    missed = [f"{fit_name(a, k)} on {x}" for a, own in draws.items() for k, d in zip(seeds, own, strict=True)
              for x in KINDS if not np.isfinite(d.get(f"fp@recall|{x}", np.array([np.nan]))[0])]
    return {"values": dict(targets), "source": TARGETS, "not_reached": missed}


# ---------------------------------------------------------------------------------------------------------------------
# Lattice position of what the scorers move
# ---------------------------------------------------------------------------------------------------------------------


def _lattice_chunk(jobs: list[tuple[Any, ...]], cfg: Mapping[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for points, score, sites in jobs:
        fit = fit_lattice(points, score, cfg)
        # The candidates that carry the fit are judged by the half that did not see them; sites are never among them.
        away = _distance(sites, fit["origin"], fit["basis"])[0] if fit["reason"] == "ok" and len(sites) \
            else np.full(len(sites), np.nan)
        out.append((node_distance(fit, points), away))
    return out


def lattice_rows(b: RoundB, t: SplitTables, table: pd.DataFrame, arms: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
                 seed: int, pool: Any) -> pd.DataFrame:
    """Weak sites off the lattice and errors next to a node at 50 false positives per frame, for every scorer.

    The lattice comes from the original proposals and scores and no scorer sees it. A gain on nodes that costs
    off-grid true sites, or more errors beside nodes, would mean that the scorer completes lattices.

    .. code-block:: python

        lattice_rows(b, t, table, {"R1": (events, points)}, 0, pool)
    """
    n, refs = len(t.ctx.frames), t.ctx.refs
    near = float(b.a.r5["lattice"]["on_grid_px"])
    own = by_frame([table[["row", "col"]].to_numpy(np.float64), table["score"].to_numpy(np.float64)],
                   table["frame"].to_numpy(), n)
    sites = by_frame([refs[["row", "col"]].to_numpy(np.float64)], refs["frame"].to_numpy(), n)
    found = chunked(pool, _lattice_chunk, [(*own[i], sites[i][0]) for i in range(n)], cfg=b.a.r5["lattice"])
    candidate, site = (np.concatenate([f[k] for f in found]) for k in (0, 1))
    start, weak = np.searchsorted(table["frame"].to_numpy(), np.arange(n)), refs["weak"].to_numpy(bool)
    kind, rows = t.ctx.frames["kind"].to_numpy(), []
    site_kind = kind[refs["frame"].to_numpy()]
    for arm, (ev, points) in arms.items():
        frame = ev["frame"].to_numpy()
        distance = candidate[start[frame] + ev["site"].to_numpy()]
        on = listed(b, ev, points, kind)
        hit = np.zeros(len(refs), bool)
        hit[ev["ref"].to_numpy()[on & (ev["status"].to_numpy() == TP)]] = True
        wrong = on & (ev["status"].to_numpy() == FP)
        for k in KINDS:
            row = {"arm": arm, "seed": seed, "kind": k, "frames": int((kind == k).sum())}
            for name, member in (("on_grid", site <= near), ("off_grid", site > near), ("no_lattice", np.isnan(site))):
                use = member & weak & (site_kind == k)
                row |= {f"weak_{name}_sites": int(use.sum()), f"weak_{name}_found": int((use & hit).sum())}
            here = wrong & (kind[frame] == k)
            row |= {"fp_near_node": int((here & (distance <= near)).sum()), "fp": int(here.sum())}
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------------------------------------------------


def direction_guard(effect: Mapping[str, Any]) -> dict[str, Any]:
    """Safeguard that only asks for a favorable direction: positive in every seed. Mixed signs leave it unresolved.

    .. code-block:: python

        direction_guard({"delta": 0.02, "seeds": [0.03, 0.01], ...})["status"]        # 'kept'
    """
    good = [v > 0 for v in effect["seeds"]]
    return {"status": "kept" if all(good) else "unresolved" if any(good) else "failed", "limit": 0.0,
            "side": "direction", **{k: effect[k] for k in ("delta", "low", "high", "seeds")}}


def judge(b: RoundB, kind: str, effects: Mapping[tuple[str, str, str], Mapping[str, Any]], families: int,
          coverage: bool, control: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The Round 7 decision for one comparison: useful effect, safeguards, trade-offs, and each family left out.

    The brief adds conditions. A gain in weak sites that comes with more bright errors at the same 50 false positives
    per frame is held for review. With ``coverage`` a gain also needs better distinct coverage (new candidates). A
    localization gain, which is a lower median error, must not raise the 90th percentile. A bright-error gain keeps
    the recalls at the common recall too, and ``control``, the effects against the shuffled weights, must agree.

    .. code-block:: python

        judge(b, "weak", effects, 82, True)["recommendation"]["action"]
    """
    rules, (quantity, measure) = b.a.r7["rules"], BENEFIT[kind]

    def at(group: str, scope: str, family: int | None, source: Mapping[Any, Any] = effects) -> Mapping[str, Any]:
        e = source[group, scope, measure if group == quantity else "difference"]
        return e if family is None else D.without(e, family)

    def once(family: int | None = None, **more: Any) -> dict[str, Any]:
        guards = {k: D.guard(at(f"{g}@50", "ZF", family), -float(rules["safeguard"])) for k, g in E7.GUARDS.items()}
        if coverage:
            guards["distinct candidate coverage"] = D.guard(at(COVERED, "ZF", family), 0.0)
        if kind == "localization":
            guards["90th percentile of the center error"] = D.guard(at("p90", "ZF", family), 0.0, "high")
        if kind == "bright":
            guards |= {f"{k} at common recall": D.guard(at(f"{g}@recall", "ZF", family), -float(rules["safeguard"]))
                       for k, g in E7.GUARDS.items()}
        if control is not None:
            guards["targeted against shuffled weights"] = direction_guard(at(quantity, "ZF", family, control))
        flags = D.trade_offs({text: {x: at(f"{g}@50", x, family) for x in E7.JUDGED_SCOPES}
                              for text, g in E7.JUDGED.items()}, float(rules["u_drop"]))
        bright = at("bright_fp@50", "ZF", family)["delta"] if kind == "weak" else 0.0
        if bright > 0:
            flags.append(f"{bright:.2f} more bright errors per frame at 50 false positives per frame")
        return D.decide(kind, at(quantity, "ZF", family), guards, flags, rules, **more)

    others = [once(f)["recommendation"]["action"] for f in range(families)]
    return once(omitted=others) | {"endpoint": f"{quantity}, mean of zone and free views, {measure}",
                                   "each_view": {x: E7.summary(at(quantity, x, None)) for x in KINDS}}


def role_of(stage: str, first: str, second: str) -> str:
    """Weight of a comparison: primary, secondary or descriptive.

    The set detectors start from the trained reference encoder and train on. A difference to the reference therefore
    mixes the new decoder with longer training, so it is described and never decided.

    .. code-block:: python

        role_of("set", "D1", "reference")        # 'descriptive'
    """
    if (first, second) == COMPARISONS[stage][0]:
        return "primary"
    return "descriptive" if stage in ("set", "diffusion") and second == REFERENCE else "secondary"


def conclusion(stage: str, comparisons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether a stage justifies replacing the reference: its declared comparison and the one with the reference agree.

    A gain over a control alone may only mean that the control is worse than the unchanged detector.

    .. code-block:: python

        conclusion("context", content["comparisons"])["replace_reference"]
    """
    first, second = COMPARISONS[stage][0]
    action = {(c["new"], c["compared_with"]): c["recommendation"]["action"] for c in comparisons}
    needed = {second: action[first, second], REFERENCE: action[first, REFERENCE]}
    words = {k: "descriptive only" if v == "none" else v.replace("the reference", k) for k, v in needed.items()}
    failed = [f"{first} against {k}: {words[k]}" for k, v in needed.items() if v != "adopt"]
    return {"candidate": first, "replace_reference": not failed, "reason": "; ".join(failed) or
            f"{first} is better than " + " and than ".join(needed)}


def interaction(draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]], m: np.ndarray) -> dict[str, Any]:
    """``(D3 - D2) - (D1 - D0)`` in weak recall: is query communication worth more in the denoising design?

    The two designs also differ in starts, training inputs, time schedule and boundary rule, not in the noise alone.

    .. code-block:: python

        interaction(draws, m)["low"]
    """
    seeds = range(len(draws["D0"]))
    value = [np.mean([(draws["D3"][k][f"weak@50|{x}"] - draws["D2"][k][f"weak@50|{x}"])
                      - (draws["D1"][k][f"weak@50|{x}"] - draws["D0"][k][f"weak@50|{x}"]) for x in ("Z", "F")], axis=0)
             for k in seeds]
    return E7.summary(D.effect(value, m))


def finished_arms(b: RoundB, stage: str) -> list[str]:
    """Arms with proposals for every seed among those that the comparisons of a stage need.

    .. code-block:: python

        finished_arms(b, "diffusion")        # ['D1', 'D2', 'D3', 'D0'] after both set stages
    """
    names = dict.fromkeys(x for pair in COMPARISONS[stage] for x in pair if x != REFERENCE)
    return [a for a in names if all(receipt(b, f"proposals-{fit_name(a, k)}") is not None for k in b.seeds)]


def evaluate_stage(b: RoundB, plan: Mapping[str, Any], stage: str, workers: int) -> dict[str, Any]:
    """Score all arms of a stage and decide its declared comparisons; writes ``decisions/<stage>.json``.

    Raises
    ------
    RuntimeError
        If an arm of the stage is unfinished: a partial stage gives no decision.

    .. code-block:: python

        evaluate_stage(b, plan, "ranking", 60)["comparisons"][0]["new"]        # 'R3'
    """
    unit = f"evaluated-{stage}"
    folder, seeds, reference = b.root / "decisions", b.seeds, plan["reference"]["arm"]
    path = folder / f"{stage}.json"
    if receipt(b, unit, hashes=True) is not None:
        return read_json(path)
    names = finished_arms(b, stage)
    missing = [a for a in stage_arms(b, stage) if a not in names]
    if missing:
        raise RuntimeError(f"unfinished arms of stage {stage}: {', '.join(missing)}")
    # The sealed targets and draws, and the matches of the reference, must be those that Round A verified.
    changed = [n for n in (S.SEAL, *(f"scored-{fit_name(reference, k)}-primary" for k in seeds))
               if S7.receipt(b.a, n, hashes=True) is None]
    if changed:
        raise RuntimeError(f"results of Round A are missing or changed: {', '.join(changed)}")
    fits = [(a, k) for a in names for k in seeds]
    with decode_pool(min(len(fits), max(1, workers // 4))) as pool:
        records = list(pool.map(score_arm, [(b, a, k, max(1, workers // len(fits))) for a, k in fits]))
    targets = S.seal_record(b.a)["recall_targets"]                   # frozen by Round A, never derived again
    new = [f for f in fits if not E7.draws_path(b.s, *f).is_file() or receipt(b, f"draws-{fit_name(*f)}") is None]
    if new:
        for (a, k), file in zip(new, E7.draw_all(b.s, new, targets, workers), strict=True):
            write_receipt(b, f"draws-{fit_name(a, k)}", "evaluation", [file], after=[f"scored-{fit_name(a, k)}"])
    draws = {REFERENCE: E7.load_draws(b.a, reference, seeds), **{a: E7.load_draws(b.s, a, seeds) for a in names}}
    t = S.load_context(b.s, "primary")
    m = E7.family_rows(b.s, t.ctx.n_families)
    kind = benefit_kind(plan, stage)
    tables = {(REFERENCE, k): reference_table(b, plan, k, hashes=True) for k in seeds}
    tables |= {(a, k): pd.read_parquet(proposals_path(b.s, a, k, "primary")) for a, k in fits}
    outputs, comparisons, all_effects = [], [], []
    with decode_pool(workers) as pool:
        if stage == "refine":
            for i, k in enumerate(seeds):
                errors = error_draws(t, S.load_events(b.a, reference, k, "primary"),
                                     {a: tables[a, k] for a in (REFERENCE, *names)}, m)
                for a, values in errors.items():
                    draws[a][i] |= values
        found = {}
        for first, second in (c for c in COMPARISONS[stage] if set(c) <= {REFERENCE, *names}):
            sides = [dict(d) for d in draws[first]], [dict(d) for d in draws[second]]
            for i, k in enumerate(seeds):
                extra = coverage_pair(t, tables[first, k], tables[second, k], m,
                                      float(b.a.r5["evaluation"]["match_radius_px"]), pool)
                for side, values in zip(sides, extra, strict=True):
                    side[i] |= values
            found[first, second] = paired(sides, m)
        for (first, second), effects in found.items():
            role = role_of(stage, first, second)
            control = found["targeted", "shuffled"] if role == "primary" and stage == "bright" else None
            decision = judge(b, kind, effects, m.shape[1], stage in NEEDS_COVERAGE, control)
            if role == "descriptive":
                decision["recommendation"] = {"action": "none", "reason": "descriptive: the set detector continues the "
                                              "training of the reference encoder"}
            comparisons.append({"new": first, "compared_with": second, "role": role,
                                **decision, "distinct_coverage": E7.summary(effects[COVERED, "ZF", "difference"])})
            all_effects.append(E7.effect_table(effects, first, second, seeds))
        described = list(pool.map(describe_arm, [(b, reference, k, True) for k in seeds]
                                  + [(b, a, k, False) for a, k in fits]))
        if stage == "ranking":
            rows = [lattice_rows(b, t, tables[REFERENCE, k], {
                REFERENCE: (S.load_events(b.a, reference, k, "primary"), E7.read_points(b.a, [(reference, k)])),
                **{a: (S.load_events(b.s, a, k, "primary"), E7.read_points(b.s, [(a, k)])) for a in names}}, k, pool)
                for k in seeds]
            outputs.append(write_table(folder / "ranking_lattice.parquet", pd.concat(rows, ignore_index=True)))
    outputs.append(write_table(folder / f"{stage}_effects.parquet", pd.concat(all_effects, ignore_index=True)))
    views = pd.concat([v for v, _ in described], ignore_index=True)
    outputs.append(write_table(folder / f"{stage}_views.parquet", views))
    content = {"stage": stage, "reference": plan["reference"], "seeds": seeds, "benefit": kind,
               "route": plan["requested"][stage], "comparisons": comparisons,
               "scored": {fit_name(a, k): r for (a, k), r in zip(fits, records, strict=True)},
               "conclusion": conclusion(stage, comparisons), "recall_targets": recall_record(targets, draws, seeds),
               "operating_points": operating_points(draws), "axes_on_F": [a for _, a in described],
               "statement": "Developmental result on validation families that earlier rounds have seen. The first "
                            "comparison is the declared one; the others explain it and carry no adoption alone. "
                            "Set detectors against the reference are descriptive. Denoising against ordinary "
                            "refinement (D3 - D1, D2 - D0) includes other starts, training inputs, times and "
                            "boundary handling."}
    if {"D0", "D1", "D2", "D3"} <= set(names):
        content["interaction"] = interaction(draws, m)
    if stage in NEEDS_COVERAGE:
        content["residual"] = residual(b, t, draws, tables, seeds)
    write_json(path, content)
    write_receipt(b, unit, "evaluation", [*outputs, path], {"actions": {
        f"{c['new']} vs {c['compared_with']}": c["recommendation"]["action"] for c in comparisons}},
        after=[f"draws-{fit_name(a, k)}" for a, k in fits])
    return content


def benefit_kind(plan: Mapping[str, Any], stage: str) -> str:
    """The sole primary benefit of a stage; for new candidates Round A decides between weak sites and close pairs.

    .. code-block:: python

        benefit_kind(plan, "refine")        # 'localization'
    """
    return plan["requested"][stage]["primary_benefit"]


def paired(sides: tuple[Sequence[Mapping[str, np.ndarray]], Sequence[Mapping[str, np.ndarray]]], m: np.ndarray
           ) -> dict[tuple[str, str, str], dict[str, Any]]:
    """All effects of Round 7, and the relative reductions of the center errors.

    .. code-block:: python

        paired((new, old), m)["p90", "ZF", "reduction"]["delta"]
    """
    effects = E7.paired_effects(*sides, m)
    pairs = {**{k: (k,) for k in KINDS}, "ZF": ("Z", "F")}
    for q, (scope, members) in itertools.product(("median", "p90"), pairs.items()):
        if f"{q}|{members[0]}" in sides[0][0]:
            value = [np.mean([D.reduction(a[f"{q}|{x}"], b[f"{q}|{x}"]) for x in members], axis=0)
                     for a, b in zip(*sides, strict=True)]
            known = np.logical_or.reduce([sides[0][0][f"families:{q}|{x}"] for x in members])
            effects[q, scope, "reduction"] = D.effect(value, m, known) | {
                side: [float(np.mean([d[f"{q}|{x}"][0] for x in members])) for d in group]
                for side, group in zip(("new", "reference"), sides, strict=True)}
    return effects


def residual(b: RoundB, t: SplitTables, draws: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
             tables: Mapping[tuple[str, int], pd.DataFrame], seeds: Sequence[int]) -> dict[str, Any]:
    """What an arm still loses on zone and free views: weak sites without an own candidate, and loose centers.

    .. code-block:: python

        residual(b, t, draws, tables, [0, 1])["D1"]["uncovered"]
    """
    one = np.ones((1, t.ctx.n_families), np.int64)
    out = {}
    for a, own in draws.items():
        covered = [coverage_pair(t, tables[a, k], tables[a, k], one, 2.0, None)[0] for k in seeds]
        out[a] = {"uncovered": [1 - float(np.mean([c[f"{COVERED}|{x}"][0] for x in ("Z", "F")])) for c in covered],
                  "lost_within_1px": [float(np.mean([d[f"weak@50|{x}"][0] - d[f"weak@50_1px|{x}"][0]
                                                     for x in ("Z", "F")])) for d in own]}
    return out


def diffusion_gate(b: RoundB, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Whether D0/D1 justify the denoising arms: competitive weak recall and a residual problem of useful size.

    Only a verified, current result counts: the receipt depends on the draws, matches, proposals and fits behind it.

    Competitive: the interval of D1 against the reference excludes a loss of the useful size (3 points). Residual: in
    both seeds D1 leaves at least that share of weak sites without a query of their own, or finds it at 2 px only.

    .. code-block:: python

        diffusion_gate(b, plan)["open"]
    """
    if receipt(b, "evaluated-set", hashes=True) is None:
        return {"open": False, "reason": "no verified and current D1 result: D0 and D1 have not been evaluated, or "
                                         "something behind the evaluation changed"}
    done, least = read_json(b.root / "decisions" / "set.json"), float(b.a.r7["rules"]["weak_gain"])
    row = next(c for c in done["comparisons"] if (c["new"], c["compared_with"]) == ("D1", REFERENCE))
    left = done["residual"]["D1"]
    competitive = row["effect"]["low"] is not None and row["effect"]["low"] > -least
    open_problem = {k: min(v) >= least for k, v in left.items()}
    reason = [] if competitive else ["D1 may lose three points or more of weak recall against the reference"]
    if not any(open_problem.values()):
        reason.append("D1 leaves neither a coverage nor a localization problem of useful size")
    return {"open": not reason, "reason": "; ".join(reason) or "competitive, with a residual problem",
            "effect": row["effect"], "residual": left}


__all__ = ["COMPARISONS", "COVERED", "REFERENCE", "axis_share", "benefit_kind", "conclusion", "coverage_pair",
           "describe_arm", "diffusion_gate", "direction_guard", "error_draws", "evaluate_stage", "finished_arms",
           "interaction", "judge", "lattice_rows", "operating_points", "paired", "ranked_points", "recall_record",
           "reference_table", "residual", "role_of", "score_arm", "share", "view_rows"]
