"""Matching and ranked results of one fit on one part, for U, Z and F separately.

Matching, ties, budgets, recall targets and pair credit are those of Rounds 3 to 5. New here: every kind of view is a
scope of its own with its own false-positive denominator, and the strata are read at the operating point of their
kind. The primary part decides; the additional part is opened by :func:`load_context` only after the primary results
are sealed.

.. code-block:: python

    t = load_context(s, "primary")
    ev = match_fit(s, t, "Mixed", 0, 2.0, pool)
    kind_curves(s, t, ev, scopes(t)["Z"]).at_budget(np.ones((1, t.ctx.n_families)), 50)["weak"]
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round4.froc import FP, IGNORED, TP, _per_family
from bragg_spotiflow.round5 import scoring as SC5
from bragg_spotiflow.round5.curves import FP_GROUPS, Curves
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.census import ANGLES, write_table
from bragg_spotiflow.round7.predict import proposals_path
from bragg_spotiflow.round7.settings import KINDS, Settings, receipt

SEAL = "primary"                                       # receipt that opens the additional part
_PART: dict[str, tuple[Part, Kernels]] = {}


# ---------------------------------------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------------------------------------


def load_context(s: Settings, name: str, matched: bool = True) -> SC5.SplitTables:
    """The saved scoring tables of a part. The additional part opens only after the primary results are sealed.

    ``matched=False`` gives the views of unmatched parents of the additional part, for a descriptive table.

    Raises
    ------
    PermissionError
        For the additional part before the seal exists.

    .. code-block:: python

        load_context(s, "primary").ctx.frames["kind"].value_counts()
    """
    if name != "primary" and receipt(s, SEAL) is None:
        raise PermissionError("the primary results are not sealed yet; the additional views stay closed")
    read = {k: pd.read_parquet(s.layout.references / f"{name}_{k}.parquet") for k in ("sites", "frames", "unresolved")}
    pairs = pd.read_parquet(s.layout.pairs / f"{name}.parquet")
    primary = pd.read_parquet(s.layout.references / "primary_frames.parquet", columns=["family_id"])
    n = primary["family_id"].nunique()
    frames, refs, unresolved = read["frames"], read["sites"], read["unresolved"]
    positions = None
    keep = (frames["matched"] == matched).to_numpy()
    if not keep.all():
        positions = np.flatnonzero(keep)
        frames, refs, unresolved, pairs = take(frames, refs, unresolved, pairs, positions)
        if not matched:
            frames["family"], n = pd.factorize(frames["family_id"])[0], frames["family_id"].nunique()
            refs["family"] = frames["family"].to_numpy()[refs["frame"].to_numpy()]
    labels = Labels(name, frames, refs, unresolved, None)
    ctx = SC4.Context(name, labels, frames, refs, pairs, n)
    return SC5.SplitTables(ctx, frames["alpha_mrad"].to_numpy(np.float64), positions)


def take(frames: pd.DataFrame, refs: pd.DataFrame, unresolved: pd.DataFrame, pairs: pd.DataFrame,
         positions: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The scoring tables of some frames with local frame and site numbers; ``source_frame`` keeps the old position.

    .. code-block:: python

        take(frames, refs, unresolved, pairs, np.array([0, 5]))[0]["source_frame"].tolist()       # [0, 5]
    """
    lookup = np.full(len(frames), -1, np.int64)
    lookup[positions] = np.arange(len(positions))
    kept = lookup[refs["frame"].to_numpy()]
    row = np.full(len(refs), -1, np.int64)
    row[kept >= 0] = np.arange(int((kept >= 0).sum()))
    new_refs = refs[kept >= 0].assign(frame=kept[kept >= 0]).reset_index(drop=True)
    where = lookup[unresolved["frame"].to_numpy()]
    new_unresolved = unresolved[where >= 0].assign(frame=where[where >= 0]).reset_index(drop=True)
    at = lookup[pairs["frame"].to_numpy()]
    p = pairs[at >= 0]
    new_pairs = p.assign(frame=at[at >= 0], a=row[p["a"].to_numpy()], b=row[p["b"].to_numpy()]).reset_index(drop=True)
    chosen = frames.iloc[positions]
    return (chosen.assign(source_frame=positions, frame=np.arange(len(positions))).reset_index(drop=True), new_refs,
            new_unresolved, new_pairs)


# ---------------------------------------------------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------------------------------------------------


def opened(s: Settings, name: str) -> tuple[Part, Kernels]:
    """The arrays of a part and the frozen measurement of I and C, opened once per process.

    .. code-block:: python

        part, kernels = opened(s, "primary")
    """
    if name not in _PART:
        _PART[name] = load_part(s, name), Kernels.load(s.layout.measure / "kernels.npz")
    return _PART[name]


def _measure_chunk(job: tuple[Settings, str, list[tuple[int, int, np.ndarray, np.ndarray]]]) -> list[dict[str, Any]]:
    s, name, items = job
    part, kernels = opened(s, name)
    return [kernels.at(part.window(i), a, rows, cols) for i, a, rows, cols in items]


def measured_table(s: Settings, t: SC5.SplitTables, table: pd.DataFrame, pool: Executor | None) -> pd.DataFrame:
    """Proposals with I and C at their original anchors, from the measured frame of the part.

    .. code-block:: python

        measured_table(s, t, pd.read_parquet(path), pool)[["I", "C", "valid_I", "valid_C"]]
    """
    n = len(t.ctx.frames)
    bounds = np.searchsorted(table["frame"].to_numpy(), np.arange(n + 1))
    source = np.arange(n) if t.positions is None else t.positions
    rows, cols = (table[f"anchor_{k}"].to_numpy(np.int64) for k in ("row", "col"))
    items = [(int(source[i]), int(t.alphas[i]), rows[a:b], cols[a:b])
             for i, (a, b) in enumerate(itertools.pairwise(bounds))]
    jobs = [(s, t.ctx.split, items[k:k + 100]) for k in range(0, n, 100)]
    parts = [r for chunk in (pool.map if pool else map)(_measure_chunk, jobs) for r in chunk]
    values = {k: np.concatenate([p[k] for p in parts]) if parts else np.empty(0) for k in ("I", "C", "valid_I",
                                                                                          "valid_C")}
    return table.assign(I=values["I"].astype(np.float32), C=values["C"].astype(np.float32),
                        valid_I=values["valid_I"].astype(bool), valid_C=values["valid_C"].astype(bool))


def load_proposals(s: Settings, t: SC5.SplitTables, arm: str, seed: int, pool: Executor | None = None) -> pd.DataFrame:
    """All raw maxima of a fit on the frames of ``t`` with measured I and C; checks that every frame was predicted.

    .. code-block:: python

        load_proposals(s, t, "Original", 1, pool)
    """
    name = f"proposals-{arm}-s{seed}-{t.ctx.split}"
    done = receipt(s, name)
    if done is None:
        raise RuntimeError(f"{name} is missing or stale")
    table = pd.read_parquet(proposals_path(s, arm, seed, t.ctx.split))
    expected = len(t.ctx.frames) if t.positions is None else done["record"]["frames"]
    if done["record"]["statistics"]["frames"] != expected:
        raise RuntimeError(f"{name} covers another number of frames")
    if t.positions is not None:
        lookup = np.full(int(done["record"]["frames"]), -1, np.int64)
        lookup[t.positions] = np.arange(len(t.positions))
        frame = lookup[table["frame"].to_numpy()]
        table = table[frame >= 0].assign(frame=frame[frame >= 0].astype(np.int32)).reset_index(drop=True)
    return measured_table(s, t, table, pool).assign(lattice_px=np.float32(np.nan))


def match_fit(s: Settings, t: SC5.SplitTables, table: pd.DataFrame, radius: float, pool: Executor | None = None
              ) -> pd.DataFrame:
    """Ranked three-class outcome of every surviving detection, with its measured classes and refinement status.

    The accepted radius is ``radius``; unresolved sites always absorb within 2 px.

    .. code-block:: python

        match_fit(s, t, table, 1.0, pool)["status"].value_counts()
    """
    ev = SC5.event_table(s, t, table, radius, pool)
    row = SC5.candidate_rows(table, ev)
    return ev.drop(columns="lattice_px").assign(refinement=table["status"].to_numpy()[row])


def check_events(t: SC5.SplitTables, ev: pd.DataFrame) -> dict[str, int]:
    """Counting identities of a matched list; raises if a detection or a site is counted twice or lost.

    .. code-block:: python

        check_events(t, ev)["tp"]
    """
    status, ref, unresolved = (ev[c].to_numpy() for c in ("status", "ref", "unresolved"))
    tp, fp, ignored = (int((status == k).sum()) for k in (TP, FP, IGNORED))
    used, taken = ref[status == TP], unresolved[status == IGNORED]
    if tp + fp + ignored != len(ev) or len(np.unique(used)) != tp or len(np.unique(taken)) != ignored:
        raise RuntimeError("a detection or a site is counted twice")
    if (t.ctx.refs["frame"].to_numpy()[used] != ev["frame"].to_numpy()[status == TP]).any():
        raise RuntimeError("a match crosses frames")
    return {"selected": len(ev), "tp": tp, "fp": fp, "ignored": ignored, "sites": len(t.ctx.refs),
            "fn": len(t.ctx.refs) - tp, "duplicates": int(ev["duplicate"].sum())}


# ---------------------------------------------------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------------------------------------------------


def scopes(t: SC5.SplitTables) -> dict[str, np.ndarray]:
    """Frame masks of the pooled list, every kind and every kind and angle: ``pooled``, ``Z``, ``Z_4``.

    .. code-block:: python

        scopes(t)["F_1"].sum()
    """
    kind, alpha = t.ctx.frames["kind"].to_numpy(), t.alphas.astype(int)
    out = {"pooled": np.ones(len(kind), bool)}
    for k in KINDS:
        if (kind == k).any():
            out |= {k: kind == k, **{f"{k}_{a}": (kind == k) & (alpha == a) for a in ANGLES}}
    return out


def strata(t: SC5.SplitTables) -> dict[str, np.ndarray]:
    """Masks of the sites of every stratum, for all and for weak sites, named ``<division>=<level>``.

    .. code-block:: python

        strata(t)["weak_thickness=20-100"].sum()
    """
    refs, frames = t.ctx.refs, t.ctx.frames
    frame, weak = refs["frame"].to_numpy(), refs["weak"].to_numpy(bool)
    out = {"below_cutoff_weak": refs["below_cutoff_weak"].to_numpy(bool),
           "undefined_weak": refs["undefined_weak"].to_numpy(bool)}
    for name, column in (("thickness", "thickness_band"), ("crowding", "crowding"), ("system", "system")):
        values = frames[column].to_numpy()
        for level in sorted(set(values)):
            mask = (values == level)[frame]
            out |= {f"{name}={level}": mask, f"weak_{name}={level}": mask & weak}
    return out


def kind_curves(s: Settings, t: SC5.SplitTables, ev: pd.DataFrame, use: np.ndarray, radius: float = 2.0,
                groups: Mapping[str, np.ndarray] | None = None, families: np.ndarray | None = None,
                n_families: int | None = None) -> Curves:
    """Curves of the frames in ``use`` with additional site ``groups`` and the false positives without a valid I.

    ``families`` replaces the family index of the frames, e.g. by the index of the view.

    .. code-block:: python

        kind_curves(s, t, ev, scopes(t)["Z"], groups=strata(t)).names()
    """
    frames = t.ctx.frames if families is None else t.ctx.frames.assign(family=families)
    n = t.ctx.n_families if n_families is None else n_families
    evaluation = s.r5["evaluation"] | {"match_radius_px": radius}
    c = Curves.build(ev, t.ctx.refs, t.ctx.pairs, frames, n, evaluation, np.asarray(use, bool))
    status, frame = ev["status"].to_numpy(), ev["frame"].to_numpy()
    keep = np.flatnonzero((status != IGNORED) & use[frame])
    keep = keep[np.argsort(-ev["logit"].to_numpy(np.float64)[keep], kind="stable")]        # the order of Curves.build
    status, family = status[keep], frames["family"].to_numpy()
    owner = family[frame[keep]]
    undefined = (status == FP) & ~ev["valid_I"].to_numpy(bool)[keep]
    c.groups["undefined_fp"], c.totals["undefined_fp"] = _per_family(np.flatnonzero(undefined), owner, n), c.frames
    hit = np.flatnonzero(status == TP)
    ref = ev["ref"].to_numpy()[keep][hit]
    site = t.ctx.refs["frame"].to_numpy()
    inside, ref_family = use[site], family[site]
    for name, mask in (groups or {}).items():
        c.groups[name] = _per_family(hit[mask[ref]], owner, n)
        c.totals[name] = np.bincount(ref_family[mask & inside], minlength=n)
    return c


def rate_group(name: str) -> bool:
    """Whether a group is a rate per frame (false positives) and not a recall.

    .. code-block:: python

        rate_group("bright_fp"), rate_group("weak")        # (True, False)
    """
    return name in ("fp", "undefined_fp", *FP_GROUPS)


def point_rows(c: Curves, marks: Sequence[float], **labels: Any) -> list[dict[str, Any]]:
    """Value, total, bracketing blocks and support of every group at every false-positive mark, plus the AP.

    .. code-block:: python

        point_rows(c, [10, 25, 50], kind="Z", angle="all")
    """
    one, rows = np.ones((1, len(c.frames)), np.int64), []
    for mark in marks:
        p = c.at_budget(one, float(mark))
        ks = {side: p[f"k_{side}"] for side in ("low", "high")}
        ends = {side: c._values(one, k, c.names()) for side, k in ks.items()}
        limit = {side: float(c.scores[k[0] - 1]) if k[0] else np.inf for side, k in ks.items()}
        gap = float(p["x_high"][0] - p["x_low"][0])
        fraction = float(mark - p["x_low"][0]) / gap if gap > 0 and ks["high"][0] > ks["low"][0] else 0.0
        for name in c.names():
            total = int(c.totals[name].sum())
            rows.append({**labels, "fp_per_frame": float(mark), "group": name, "total": total,
                         "families": int((c.totals[name] > 0).sum()),
                         "value": (float(mark) if name == "fp" else float(p[name][0])) if p["supported"][0] else np.nan,
                         "supported": bool(p["supported"][0]) and total > 0,
                         "value_low": float(ends["low"][name][0]), "value_high": float(ends["high"][name][0]),
                         "fp_low": float(p["x_low"][0]), "fp_high": float(p["x_high"][0]), "fraction": fraction,
                         "score_low": limit["low"], "score_high": limit["high"]})
    rows.append({**labels, "fp_per_frame": np.nan, "group": "ap", "total": int(c.ref_total.sum()),
                 "families": int((c.ref_total > 0).sum()), "value": float(c.ap(one)[0]), "supported": True})
    return rows


def cutoff_rows(t: SC5.SplitTables, ev: pd.DataFrame, cutoff: float, **labels: Any) -> list[dict[str, Any]]:
    """Integer counts of the real list ``score >= cutoff`` in every scope: detections, errors, sites and fallbacks.

    .. code-block:: python

        cutoff_rows(t, ev, 0.3, cutoff_from="pooled")[0]["fp_per_frame"]
    """
    above = ev[ev["logit"].to_numpy(np.float64) >= cutoff]
    status, frame = above["status"].to_numpy(), above["frame"].to_numpy()
    refs = t.ctx.refs
    found = np.zeros(len(refs), bool)
    found[above["ref"].to_numpy()[status == TP]] = True
    rows = []
    for name, use in scopes(t).items():
        here, sites = use[frame], use[refs["frame"].to_numpy()]
        tp, fp, ignored = (int((here & (status == k)).sum()) for k in (TP, FP, IGNORED))
        n = int(use.sum())
        row = {**labels, "scope": name, "cutoff": float(cutoff), "frames": n, "detections": tp + fp + ignored, "tp": tp,
               "fp": fp, "ignored": ignored, "sites": int(sites.sum()), "fn": int(sites.sum()) - tp,
               "fp_per_frame": fp / n if n else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan,
               "recall": tp / sites.sum() if sites.any() else np.nan,
               "duplicates": int((here & above["duplicate"].to_numpy(bool)).sum()),
               "near_duplicates": int((here & above["near_duplicate"].to_numpy(bool)).sum()),
               "fallbacks": int((here & (above["refinement"].to_numpy() > 0)).sum()),
               "bright_fp": int((here & (status == FP) & above["bright"].to_numpy(bool)).sum()),
               "undefined_I_fp": int((here & (status == FP) & ~above["valid_I"].to_numpy(bool)).sum())}
        for group in ("weak", "visible_weak", "visible", "bright_ref", "strong_quarter"):
            member = sites & refs[group].to_numpy(bool)
            row |= {f"{group}_sites": int(member.sum()), f"{group}_found": int((member & found).sum())}
        rows.append(row)
    return rows


def result_paths(s: Settings, arm: str, seed: int, part: str) -> dict[str, Path]:
    """Files of the scoring results of a fit on a part.

    .. code-block:: python

        result_paths(s, "Mixed", 0, "primary")["events"]
    """
    name = f"{arm}-s{int(seed)}_{part}"
    return {"events": s.layout.matches / f"{name}.parquet", "events_1px": s.layout.matches / f"{name}_1px.parquet",
            **{k: s.layout.scores / f"{name}_{k}.parquet" for k in ("points", "counts", "families", "curve")}}


def curve_rows(c: Curves, limit: float, count: int = 400, **labels: Any) -> pd.DataFrame:
    """Recall, precision, bright errors and close pairs up to ``limit`` FP per frame on about ``count`` real blocks.

    .. code-block:: python

        curve_rows(c, 100.0, kind="Z")[["fp_per_frame", "weak", "precision"]]
    """
    whole = c.curve()
    end = int(np.searchsorted(whole["x"], limit, side="right"))
    index = np.unique(np.linspace(0, max(end - 1, 0), count).round().astype(int))
    after = np.r_[0, c.ends][index]

    def share(name: str) -> np.ndarray:
        total = c.totals[name].sum()
        return np.searchsorted(np.sort(np.concatenate(c.groups[name])), after, side="left") / (total or np.nan)

    return pd.DataFrame({**labels, "fp_per_frame": whole["x"][index], "weak": whole["y_weak"][index],
                         "all": whole["y_all"][index], "precision": whole["precision"][index],
                         "bright_fp": share("bright_fp"), "pair_primary": share("pair_primary"),
                         "score": whole["threshold"][index]})


def score_fit(s: Settings, arm: str, seed: int, part: str, pool: Executor | None,
              cutoffs: Mapping[str, float] | None = None, matched: bool = True) -> dict[str, Any]:
    """Match a fit on a part and write its events, ranked points, counts at frozen cutoffs and per-family counts.

    On the primary part the two cutoffs at 50 false positives per frame (from U, Z and F pooled, and from U alone) are
    derived here; on the additional part they must be given and are applied unchanged.

    .. code-block:: python

        score_fit(s, "Mixed", 0, "primary", pool)["cutoffs"]
    """
    e = s.r5["evaluation"]
    t = load_context(s, part, matched)
    table = load_proposals(s, t, arm, seed, pool)
    table_part = part if matched else f"{part}-unmatched"
    paths = result_paths(s, arm, seed, table_part)
    labels = {"arm": arm, "seed": int(seed), "part": table_part}
    budget, points, families, checks, curves = float(e["budget"]), [], [], {}, []
    groups = strata(t)
    for radius in (float(e["match_radius_px"]), float(e["sensitivity_match_px"])):
        ev = match_fit(s, t, table, radius, pool)
        checks[f"{radius:g}px"] = check_events(t, ev)
        write_table(paths["events" if radius == e["match_radius_px"] else "events_1px"], ev)
        for name, use in scopes(t).items():
            kind, _, angle = name.partition("_")
            main = radius == e["match_radius_px"]
            c = kind_curves(s, t, ev, use, radius, groups if main and not angle else {
                k: groups[k] for k in ("below_cutoff_weak", "undefined_weak")})
            own = {**labels, "kind": kind, "angle": angle or "all", "radius_px": radius}
            points += point_rows(c, e["fp_marks"], **own)
            if main and not angle:
                curves.append(curve_rows(c, 4 * budget, **own))
                families.append(c.family_counts(budget).assign(**own))
                if cutoffs is None and name in ("pooled", "U"):
                    checks[f"cutoff_{name}"] = c.thresholds([budget])[f"{budget:g}"]
        if radius == e["match_radius_px"]:
            used = cutoffs or {k: checks[f"cutoff_{k}"]["threshold"] for k in ("pooled", "U")}
            counts = [r for k, v in used.items() for r in cutoff_rows(t, ev, v, cutoff_from=k, **labels)]
    write_table(paths["points"], pd.DataFrame(points))
    write_table(paths["counts"], pd.DataFrame(counts))
    write_table(paths["families"], pd.concat(families, ignore_index=True))
    write_table(paths["curve"], pd.concat(curves, ignore_index=True))
    return {**labels, "cutoffs": used, "checks": checks, "proposals": len(table), "frames": len(t.ctx.frames),
            "maxima_per_frame": len(table) / max(len(t.ctx.frames), 1),
            "suppressed": int((table["suppressor_2"] >= 0).sum()),
            "refinement_status": {str(k): int(v) for k, v in table["status"].value_counts().items()}}


def load_events(s: Settings, arm: str, seed: int, part: str, radius: float = 2.0,
                columns: Sequence[str] | None = None) -> pd.DataFrame:
    """The saved events of a scored fit, or some of their columns.

    .. code-block:: python

        load_events(s, "Mixed", 1, "primary", columns=["frame", "logit", "status"])
    """
    path = result_paths(s, arm, seed, part)["events" if radius == 2.0 else "events_1px"]
    return pd.read_parquet(path, columns=None if columns is None else list(columns))


def seal_record(s: Settings) -> dict[str, Any]:
    """The sealed cutoffs, recall targets and settings of the primary analysis.

    .. code-block:: python

        seal_record(s)["cutoffs"]["Mixed-s0"]["pooled"]
    """
    if receipt(s, SEAL) is None:
        raise RuntimeError("the primary results are not sealed")
    return read_json(s.layout.scores / "seal.json")


__all__ = ["SEAL", "check_events", "curve_rows", "cutoff_rows", "kind_curves", "load_context", "load_events",
           "load_proposals", "match_fit", "measured_table", "opened", "point_rows", "rate_group", "result_paths",
           "scopes", "score_fit", "seal_record", "strata", "take"]
