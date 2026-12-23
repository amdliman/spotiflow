"""Reference audit: continuous potential evidence at predictions and references, controls, z sweep, angles, lattice.

Nothing here changes a label. All inputs are saved predictions, the unchanged A7 functions, the original ``dataPots``
and the original structure files. Validation only.

Per frame (:func:`frame_evidence`), at every selected prediction (TP, FP), every reference (matched, missed) and one
matched random control per prediction:

- linear height of A7's blurred plane at the nearest pixel and its bilinear value, ring median (background), scaled
  MAD, contrast ``(height - background) / (height + background)`` and A7's ``z`` (``inf`` kept; ``flat_ring`` marks a
  zero MAD), and whether the nearest pixel is a local maximum of the blurred plane;
- distances to the nearest accepted and nearest rejected A7 candidate, the latter's ``z``, and whether the site lies on
  a pixel ignored in training;
- visibility in the CBED frame: mean log-window input inside the geometric disk minus the median of the surrounding
  ring, in scaled MADs of that ring;
- strength expected there from the original structure (:mod:`bragg_spotiflow.round2.lattice`): the largest kinematic
  amplitude within 2 px, scaled to ``I_G`` on the stronger half of the frame's references. A reference is
  ``lattice_support``-ed when this explains at least a quarter of its own ``I_G``; any other site when it reaches the
  5th percentile of the frame's accepted ``I_G``.

**Controls.** For each selected prediction one random position of the same frame with the same distance-from-beam bin
and the same number class of accepted references within 8 px, at least 3 px from every selected anchor (the
suppression rule) and, for FP controls, without an unclaimed reference within 2 px (the condition that makes a
prediction an FP). Predictions without an eligible position are counted as uncovered and leave paired comparisons.

.. code-block:: python

    sites = validation_sites(s, frames, workers=64)            # every A7 candidate with z, I_G and rejection reason
    ev = collect_evidence(s, val, events, refs, sites, cutoff, workers=64)
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from bragg_spotiflow import a7 as A7
from bragg_spotiflow import metrics as MT
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round2 import lattice as LT
from bragg_spotiflow.round2.batches import near_mask
from bragg_spotiflow.round2.lineage import bilinear
from bragg_spotiflow.round2.munshi import distance_order_match
from bragg_spotiflow.round2.settings import Settings

DENSITY_EDGES = (1, 2, 3, 5)               # accepted references within the density radius: 0, 1, 2, 3-4, 5+
LATTICE_FRACTION = 0.25                    # share of a reference's I_G that the lattice must explain
MIN_VISIBILITY_SENSITIVITY = 0.25          # below this share of visible matched references the test decides nothing
Z_BINS = (-np.inf, 2.0, 4.0, 5.0, 6.0, 7.0, np.inf)
DIAGNOSES = ("detector_failure", "possible_reference_omission", "possible_spurious_reference", "low_observability",
             "unresolved")


# ---------------------------------------------------------------------------------------------------------------------
# Every A7 candidate of the validation frames
# ---------------------------------------------------------------------------------------------------------------------


def rejection_reason(rows: np.ndarray, cols: np.ndarray, z: np.ndarray, radius_px: float, z_min: float = A7.Z_MIN
                     ) -> np.ndarray:
    """``accepted``, ``low_z``, ``beam``, ``border`` or ``low_z+geometry`` for each A7 candidate.

    .. code-block:: python

        rejection_reason(rows, cols, z, direct_beam_radius_px(2.0))
    """
    edge = np.minimum.reduce([rows, cols, 255 - rows, 255 - cols]) < A7.MAXIMA_OPTIONS["edgeBoundary"]
    beam = np.hypot(rows - A7.CENTER[0], cols - A7.CENTER[1]) <= radius_px
    low = ~(z >= z_min)
    return np.select([~low & ~beam & ~edge, low & (beam | edge), low, beam],
                     ["accepted", "low_z+geometry", "low_z", "beam"], default="border")


def _sites_job(args: tuple[str, str, np.ndarray, np.ndarray, float]) -> pd.DataFrame:
    root, rel, frames, depths, alpha = args
    with h5py.File(Path(root) / rel, "r") as f:
        pots = f["dataPots"][()]
    out = []
    for frame, t in zip(frames.tolist(), depths.tolist(), strict=True):
        table = A7.candidates(np.ascontiguousarray(pots[:, :, t]))
        table["reason"] = rejection_reason(table["row"].to_numpy(), table["col"].to_numpy(), table["z"].to_numpy(),
                                           A7.direct_beam_radius_px(alpha))
        table.insert(0, "frame", np.int32(frame))
        out.append(table)
    return pd.concat(out, ignore_index=True)


def validation_sites(s: Settings, frames: pd.DataFrame, references: pd.DataFrame, workers: int) -> pd.DataFrame:
    """All A7 candidates of the frames; raises unless the accepted ones equal the official labels exactly.

    .. code-block:: python

        sites = validation_sites(s, val.frames, val.references, workers=64)
        sites["reason"].value_counts()
    """
    jobs = [(s.v2["paths"]["data_root"], rel, g["frame"].to_numpy(), g["depth_index"].to_numpy(),
             float(g["alpha_mrad"].iloc[0])) for rel, g in frames.groupby("rel_path", sort=True)]
    with ProcessPoolExecutor(workers) as pool:
        sites = pd.concat(pool.map(_sites_job, jobs, chunksize=2), ignore_index=True)
    sites = sites.sort_values("frame", kind="stable").reset_index(drop=True)
    sites["reason"] = sites["reason"].astype("category")
    accepted = sites[sites["reason"] == "accepted"]
    official = references.merge(frames[["frame_id", "frame"]], on="frame_id").sort_values(["frame", "ordinal"])
    same = len(accepted) == len(official) and all(
        np.array_equal(accepted[c].to_numpy(np.float64), official[c].to_numpy(np.float64))
        for c in ("frame", "row", "col", "z", "I_G"))
    if not same:
        raise RuntimeError("re-running A7 does not reproduce the official labels")
    return sites


# ---------------------------------------------------------------------------------------------------------------------
# Evidence and controls of one frame
# ---------------------------------------------------------------------------------------------------------------------


def site_evidence(plane: np.ndarray, blur: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> dict[str, np.ndarray]:
    """A7's quantities at arbitrary subpixel positions (its blur, ring, nearest-pixel and bilinear conventions).

    .. code-block:: python

        site_evidence(plane, gaussian_filter(plane, 0.5), rows, cols)["z"]
    """
    rows, cols = np.asarray(rows, np.float64), np.asarray(cols, np.float64)
    ri, ci = np.rint(rows).astype(int), np.rint(cols).astype(int)
    background, mad = A7.ring_statistics(blur, ri, ci)
    z, strength = A7.significance(blur, rows, cols)
    height = blur[ri, ci].astype(np.float64)
    total = height + background
    contrast = np.divide(height - background, total, out=np.zeros(len(rows)), where=total > 0)
    # A background far below the frame's typical level: there ``z`` measures numerical residue, not a visible peak.
    typical = float(np.median(blur))
    peak = blur >= maximum_filter(blur, 3)
    return {"height": height, "value": bilinear(plane, rows, cols), "background": background, "mad": mad,
            "contrast": contrast, "z": z, "I_G_site": strength, "flat_ring": mad <= 0,
            "near_zero_background": background < 1e-3 * typical, "local_maximum": peak[ri, ci]}


def visibility(window: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: float) -> np.ndarray:
    """Disk mean minus ring median (radius to radius + 3 px) of the CBED input window, in scaled ring MADs.

    .. code-block:: python

        visibility(window, rows, cols, radius=2.5)
    """
    k = int(np.ceil(radius + 3))
    dr, dc = (g.ravel() for g in np.mgrid[-k:k + 1, -k:k + 1])
    d = np.hypot(dr, dc)
    r0, c0 = np.rint(rows).astype(int)[:, None], np.rint(cols).astype(int)[:, None]

    def take(m: np.ndarray) -> np.ndarray:
        return window[np.clip(r0 + dr[m], 0, 255), np.clip(c0 + dc[m], 0, 255)].astype(np.float64)

    if not len(rows):
        return np.empty(0)
    ring = take((d > radius) & (d <= radius + 3))
    median = np.median(ring, axis=1)
    mad = 1.4826 * np.median(np.abs(ring - median[:, None]), axis=1)
    # Floor at the window's float resolution: a constant ring would otherwise give an infinite score.
    return (take(d <= radius).mean(axis=1) - median) / np.maximum(mad, 1e-3)


def density_class(points: np.ndarray, refs: np.ndarray, radius: float, own: np.ndarray | None = None) -> np.ndarray:
    """Class of the number of references within ``radius`` (:data:`DENSITY_EDGES`), minus an own matched reference.

    .. code-block:: python

        density_class(points, refs, 8.0)
    """
    n = np.array([len(x) for x in cKDTree(refs).query_ball_point(points, radius)], int) if len(refs) and len(
        points) else np.zeros(len(points), int)
    return np.digitize(n - (0 if own is None else own.astype(int)), DENSITY_EDGES)


def matched_controls(rng: np.random.Generator, points: np.ndarray, is_tp: np.ndarray, anchors: np.ndarray,
                     refs: np.ndarray, unclaimed: np.ndarray, geometry: np.ndarray, radial_bin: float,
                     density_radius: float, nms: float = 3.0, match: float = 2.0) -> np.ndarray:
    """One control position per prediction (NaN where no eligible position exists); see the module docstring.

    .. code-block:: python

        ctl = matched_controls(rng, pred_rc, tp, anchors, ref_rc, unclaimed, geometric_mask(1.0), 8.0, 8.0)
    """
    out = np.full((len(points), 2), np.nan)
    free = geometry & ~near_mask(anchors, np.nextafter(nms, 0))
    free_fp = free & ~near_mask(refs[unclaimed], match)
    count = np.zeros((256, 256), np.int32)
    if len(refs):
        k = int(np.ceil(density_radius))
        dr, dc = (g.ravel() for g in np.mgrid[-k:k + 1, -k:k + 1])
        disk = dr**2 + dc**2 <= density_radius**2
        base = np.rint(refs).astype(int)
        rr, cc = base[:, :1] + dr[disk], base[:, 1:] + dc[disk]
        ok = (rr >= 0) & (rr < 256) & (cc >= 0) & (cc < 256)
        np.add.at(count, (rr[ok], cc[ok]), 1)
    n_class = len(DENSITY_EDGES) + 1
    point_class = density_class(points, refs, density_radius, own=is_tp)
    point_bin = (np.hypot(*(points - 128.0).T) / radial_bin).astype(int) * n_class + point_class
    for flag, mask in ((True, free), (False, free_fp)):
        want = np.flatnonzero(is_tp == flag)
        rc = np.argwhere(mask)
        if not len(want) or not len(rc):
            continue
        cls = np.digitize(count[rc[:, 0], rc[:, 1]], DENSITY_EDGES)
        key = (np.hypot(*(rc - 128.0).T) / radial_bin).astype(int) * n_class + cls
        order = np.argsort(key, kind="stable")
        lo = np.searchsorted(key[order], point_bin[want])
        size = np.searchsorted(key[order], point_bin[want], side="right") - lo
        pick = lo + np.floor(rng.random(len(want)) * size).astype(int)
        got = size > 0
        out[want[got]] = rc[order[pick[got]]]
    # Predictions are subpixel; jitter inside the pixel keeps distances comparable.
    out += rng.uniform(-0.5, 0.5, out.shape)
    return np.where(np.isfinite(out), np.clip(out, 0, 255), out)


def nearest(points: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to and index of the nearest target (``inf`` and -1 without targets).

    .. code-block:: python

        d, i = nearest(points, accepted_rc)
    """
    if not len(points) or not len(targets):
        return np.full(len(points), np.inf), np.full(len(points), -1)
    return cKDTree(targets).query(points)


def frame_evidence(plane: np.ndarray, window: np.ndarray, alpha: float, points: Mapping[str, np.ndarray],
                   sites: pd.DataFrame, reflections: pd.DataFrame | None) -> pd.DataFrame:
    """Evidence at the positions of each named group (e.g. ``prediction``, ``control``, ``reference``) of one frame.

    .. code-block:: python

        frame_evidence(plane, window, 4, {"prediction": rc}, sites_of_frame, reflections)
    """
    blur = gaussian_filter(plane, sigma=A7.MAXIMA_OPTIONS["sigma"])
    accepted = sites["reason"].to_numpy() == "accepted"
    rc = sites[["row", "col"]].to_numpy(np.float64)
    z = sites["z"].to_numpy(np.float64)
    ignored = np.zeros((256, 256), bool)
    pixel = np.rint(rc[~accepted]).astype(int)
    ignored[pixel[:, 0], pixel[:, 1]] = True
    gain, limit = float("nan"), float("nan")
    if reflections is not None:
        gain, limit = LT.strength_calibration(rc[accepted], sites["I_G"].to_numpy(np.float64)[accepted], reflections)
    parts = []
    for name, p in points.items():
        ok = np.isfinite(p).all(axis=1)
        q = p[ok]
        d_acc, _ = nearest(q, rc[accepted])
        d_rej, i_rej = nearest(q, rc[~accepted])
        e = site_evidence(plane, blur, q[:, 0], q[:, 1])
        e |= {"accepted_px": d_acc, "rejected_px": d_rej,
              "rejected_z": np.where(i_rej >= 0, z[~accepted][i_rej], np.nan) if (~accepted).any() else np.full(
                  len(q), np.nan),
              "on_ignored": ignored[np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)],
              "visibility": visibility(window, q[:, 0], q[:, 1], disk_radius_px(alpha))}
        expected = gain * LT.strongest_within(q, reflections) if np.isfinite(gain) else np.full(len(q), np.nan)
        need = LATTICE_FRACTION * e["I_G_site"] if name == "reference" else limit
        e |= {"expected_I_G": expected, "lattice_checked": np.isfinite(expected),
              "lattice_support": np.isfinite(expected) & (expected >= need)}
        t = pd.DataFrame(e)
        t.insert(0, "group", name)
        t.insert(1, "item", np.flatnonzero(ok))
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# All frames of one prediction table
# ---------------------------------------------------------------------------------------------------------------------


def structure_paths(s: Settings) -> pd.Series:
    """Original structure file of every specimen (``uuid``), from the dataset catalog.

    .. code-block:: python

        structure_paths(s).loc[uuid]
    """
    root = Path(s.v2["paths"]["data_root"])
    raw = pd.read_pickle(root / s.v2["data"]["catalog"])
    raw = raw.assign(uuid=raw["uuid"].astype(str)).drop_duplicates("uuid").set_index("uuid")
    return raw["structure_save_name"].map(lambda p: str(root.joinpath(*str(p).split("/")[-3:])))


def _reflections_job(args: tuple[str, str]) -> tuple[str, pd.DataFrame | None, str]:
    uuid, path = args
    try:
        atoms, thermal = LT.read_xyz(path)
    except (OSError, ValueError) as exc:
        return uuid, None, f"structure not usable: {exc}"
    basis = LT.primitive_lattice(atoms)
    if basis is None:
        return uuid, None, "no lattice translation found"
    return uuid, LT.projected_reflections(atoms, basis, thermal).astype(np.float32), ""


def specimen_reflections(s: Settings, uuids: list[str], workers: int) -> tuple[dict[str, pd.DataFrame], dict]:
    """Projected reflections per specimen, and the specimens for which the check is unavailable with the reason.

    .. code-block:: python

        refl, unavailable = specimen_reflections(s, val.frames["uuid"].unique().tolist(), 32)
    """
    paths = structure_paths(s)
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(_reflections_job, [(u, paths.get(u, "")) for u in uuids]))
    return {u: r for u, r, _ in res if r is not None}, {u: why for u, r, why in res if r is None}


def _evidence_job(args: tuple[Any, ...]) -> pd.DataFrame:
    root, rel, alpha, items, options = args
    with h5py.File(Path(root) / rel, "r") as f:
        pots = f["dataPots"][()]
    geometry = geometric_mask(alpha)
    out = []
    for it in items:
        plane = np.ascontiguousarray(pots[:, :, it["depth"]])
        pred, tp, refs = it["pred"], it["tp"], it["refs"]
        rng = np.random.default_rng(stream_seed("round2-controls", options["seed"], it["frame_id"]))
        control = matched_controls(rng, pred, tp, it["anchors"], refs, ~it["claimed"], geometry,
                                   options["radial_bin"], options["density_radius"])
        points = {"prediction": pred, "control": control, "reference": refs}
        if options["reflections"] is not None:
            strength = it["sites"].loc[it["sites"]["reason"] == "accepted", "I_G"].to_numpy(np.float64)
            points["lattice_only"] = lattice_only_sites(refs, strength, pred, options["reflections"], geometry)
        t = frame_evidence(plane, it["window"], alpha, points, it["sites"], options["reflections"])
        rc = np.concatenate([x[np.isfinite(x).all(axis=1)] for x in points.values()])
        t["row"], t["col"] = rc[:, 0], rc[:, 1]
        t.insert(0, "frame", np.int32(it["frame"]))
        out.append(t)
    return pd.concat(out, ignore_index=True)


def collect_evidence(s: Settings, data: Any, ev: pd.DataFrame, refs: pd.DataFrame, sites: pd.DataFrame, cutoff: float,
                     reflections: Mapping[str, pd.DataFrame], workers: int) -> pd.DataFrame:
    """Evidence at every selected prediction, its control and every reference of the split.

    Columns added to :func:`frame_evidence`: ``event`` (TP, FP, matched_ref, FN, control_TP, control_FP, and
    lattice_only: reflections expected at reference strength that neither A7 nor the model lists), ``source`` (row of
    ``ev`` or ``refs``), ``family``, ``alpha_mrad``, ``thickness_A``, ``weak``.

    .. code-block:: python

        table = collect_evidence(s, val, ev, refs, sites, cutoff, reflections, workers=64)
    """
    a = s.r2["audit"]
    keep = np.flatnonzero(ev["logit"].to_numpy(np.float64) >= cutoff)
    pred = ev.iloc[keep]
    claimed = np.zeros(len(refs), bool)
    claimed[pred["ref"].to_numpy()[pred["tp"].to_numpy(bool)]] = True
    rc_p, tp = pred[["refined_row", "refined_col"]].to_numpy(np.float64), pred["tp"].to_numpy(bool)
    # Saved tables without integer anchors: the anchor is within a pixel of the refined position.
    has_anchor = "anchor_row" in pred
    rc_a = pred[["anchor_row", "anchor_col"]].to_numpy(np.float64) if has_anchor else np.rint(rc_p)
    rc_r = refs[["row", "col"]].to_numpy(np.float64)
    gp, gr = pred.groupby("frame").indices, refs.groupby("frame").indices
    bounds = np.searchsorted(sites["frame"].to_numpy(), np.arange(len(data.frames) + 1))
    none = np.empty(0, np.int64)
    jobs = []
    for rel, g in data.frames.groupby("rel_path", sort=True):
        items = []
        for f, t, fid in zip(g["frame"], g["depth_index"], g["frame_id"], strict=True):
            i, j = gp.get(f, none), gr.get(f, none)
            items.append({"frame": int(f), "depth": int(t), "frame_id": fid, "pred": rc_p[i], "tp": tp[i],
                          "anchors": rc_a[i], "refs": rc_r[j], "claimed": claimed[j],
                          "sites": sites.iloc[bounds[f]:bounds[f + 1]][["row", "col", "z", "I_G", "reason"]],
                          "window": np.asarray(data.inputs[f])})
        jobs.append((s.v2["paths"]["data_root"], rel, float(g["alpha_mrad"].iloc[0]), items,
                     {"seed": int(a["control_seed"]), "radial_bin": float(a["control_radial_bin_px"]),
                      "density_radius": float(a["control_density_radius_px"]),
                      "reflections": reflections.get(g["uuid"].iloc[0])}))
    with ProcessPoolExecutor(workers) as pool:
        out = pd.concat(pool.map(_evidence_job, jobs), ignore_index=True)
    frame, item, group = out["frame"].to_numpy(), out["item"].to_numpy(), out["group"].to_numpy()
    source = np.zeros(len(out), np.int64)
    for name, groups in (("prediction", gp), ("control", gp), ("reference", gr)):
        for f, idx in pd.Series(np.arange(len(out))[group == name]).groupby(frame[group == name]):
            source[idx.to_numpy()] = groups[f][item[idx.to_numpy()]]
    is_ref, extra = group == "reference", group == "lattice_only"
    hit = np.where(is_ref, claimed[np.where(is_ref, source, 0)], tp[np.where(is_ref, 0, source)] if len(tp) else False)
    out["event"] = np.select(
        [extra, is_ref & hit, is_ref, (group == "prediction") & hit, group == "prediction", hit],
        ["lattice_only", "matched_ref", "FN", "TP", "FP", "control_TP"], default="control_FP")
    out["source"] = np.where(is_ref, source, keep[np.where(is_ref, 0, source)] if len(keep) else -1)
    out.loc[extra, "source"] = -1
    out["weak"] = np.where(is_ref, refs["weak"].to_numpy(bool)[np.where(is_ref, source, 0)], False)
    for c in ("family", "alpha_mrad", "thickness_A"):
        out[c] = data.frames[c].to_numpy()[frame]
    return out.drop(columns=["group", "item"]).sort_values(["frame", "event", "source"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Enrichment against matched controls
# ---------------------------------------------------------------------------------------------------------------------


def near_rejected_flags(t: pd.DataFrame, distances: list[float]) -> pd.DataFrame:
    """Boolean features of a site compared between FPs and controls.

    .. code-block:: python

        near_rejected_flags(table, [1.0, 2.0]).mean()
    """
    out = {"on_ignored_pixel": t["on_ignored"].to_numpy(bool)}
    for d in distances:
        near = t["rejected_px"].to_numpy() <= d
        out[f"rejected_within_{d:g}px"] = near
        z = t["rejected_z"].to_numpy()
        for lo, hi in itertools.pairwise(Z_BINS):
            out[f"rejected_within_{d:g}px_z_{lo:g}_{hi:g}"] = near & (z >= lo) & (z < hi)
        # z >= 7 but rejected: beam or border rule. z in [6, 7): just below the official threshold.
        out[f"rejected_within_{d:g}px_z_near7"] = near & (z >= 6) & (z < 7)
    out["z_at_site_ge7"] = t["z"].to_numpy() >= A7.Z_MIN
    out["local_maximum"] = t["local_maximum"].to_numpy(bool)
    out["lattice_support"] = t["lattice_support"].to_numpy(bool)
    return pd.DataFrame(out, index=t.index)


def enrichment(t: pd.DataFrame, event: str, distances: list[float], n_families: int, multiplicity: np.ndarray
               ) -> pd.DataFrame:
    """Fraction of ``event`` sites and of their controls with each feature; paired difference with family interval.

    Only events with a control enter the paired columns; ``all_events`` keeps the fraction over every event.

    .. code-block:: python

        enrichment(table, "FP", [1.0, 2.0], F, draws)
    """
    e, c = t[t["event"] == event], t[t["event"] == f"control_{event}"]
    fe, fc = near_rejected_flags(e, distances), near_rejected_flags(c, distances)
    covered = e["source"].isin(c["source"]).to_numpy()
    m = np.vstack([np.ones(n_families), multiplicity])

    def totals(flag: np.ndarray, family: np.ndarray) -> np.ndarray:
        return m @ np.bincount(family, weights=flag.astype(np.float64), minlength=n_families)

    n = totals(covered, e["family"].to_numpy())
    rows = []
    for k in fe:
        a = totals(fe[k].to_numpy() & covered, e["family"].to_numpy())
        b = totals(fc[k].to_numpy(), c["family"].to_numpy())
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(n > 0, (a - b) / n, np.nan)
        rows.append({"event": event, "feature": k, "events": len(e), "controls": len(c),
                     "coverage": float(covered.mean()) if len(e) else np.nan, "count_events": int(fe[k].sum()),
                     "all_events": float(fe[k].mean()) if len(e) else np.nan,
                     "covered_events": float(a[0] / n[0]) if n[0] else np.nan,
                     "control": float(b[0] / n[0]) if n[0] else np.nan, "difference": float(d[0]),
                     **MT.summary_interval(d[1:])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------------------------------------------------


def visible_sites(t: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Sites whose disk stands out in the CBED frame, and how informative that test is at each angle.

    ``visible``: visibility above the 95th percentile of the random controls of the same angle (5% false positives by
    construction). ``matched_visible`` is the share of *found* references passing it, i.e. the sensitivity of the test.

    .. code-block:: python

        visible, power = visible_sites(table)
    """
    control = t["event"].isin(["control_FP", "control_TP"]).to_numpy()
    limit = t[control].groupby("alpha_mrad")["visibility"].quantile(0.95)
    visible = t["visibility"].to_numpy() > t["alpha_mrad"].map(limit).fillna(np.inf).to_numpy()
    rows = []
    for angle, g in t.assign(visible=visible).groupby("alpha_mrad"):
        share = g.groupby("event")["visible"].mean()
        rows.append({"alpha_mrad": int(angle), "limit": float(limit.get(angle, np.nan)),
                     "matched_visible": float(share.get("matched_ref", np.nan)),
                     "missed_visible": float(share.get("FN", np.nan)),
                     "weak_missed_visible": float(g.loc[(g["event"] == "FN") & g["weak"], "visible"].mean())})
    power = pd.DataFrame(rows)
    return visible, power.assign(informative=power["matched_visible"] >= MIN_VISIBILITY_SENSITIVITY)


def diagnose(t: pd.DataFrame) -> pd.Series:
    """One diagnosis per FP, FN and FP control from fixed rules (first that applies).

    FP (and FP controls, whose rate is the chance level of each rule):

    1. ``possible_reference_omission``: ``lattice_support`` and a rejected A7 candidate with positive ``z`` within
       2 px, i.e. the structure and the potential both show something that the rule did not accept.
    2. ``detector_failure``: the lattice check was possible and gives no support.
    3. ``unresolved``: support without a potential maximum, or no lattice check.

    FN:

    1. ``possible_spurious_reference``: the lattice check was possible and does not explain the reference.
    2. ``detector_failure``: supported and visible in the CBED frame.
    3. ``low_observability``: supported, not visible, at an angle where the visibility test is informative.
    4. ``unresolved``: everything else, including invisible misses where the test also fails on most found references.

    .. code-block:: python

        diagnose(table).value_counts()
    """
    visible, power = visible_sites(t)
    informative = t["alpha_mrad"].isin(power.loc[power["informative"], "alpha_mrad"]).to_numpy()
    checked, support = t["lattice_checked"].to_numpy(bool), t["lattice_support"].to_numpy(bool)
    potential = (t["rejected_px"].to_numpy() <= 2.0) & (t["rejected_z"].to_numpy() > 0)
    fp = t["event"].isin(["FP", "control_FP"]).to_numpy()
    fn = (t["event"] == "FN").to_numpy()
    return pd.Series(np.select(
        [fp & support & potential, fp & checked & ~support, fp, fn & checked & ~support, fn & support & visible,
         fn & support & informative, fn],
        ["possible_reference_omission", "detector_failure", "unresolved", "possible_spurious_reference",
         "detector_failure", "low_observability", "unresolved"], default=""), index=t.index)


def diagnosis_table(t: pd.DataFrame, n_families: int, multiplicity: np.ndarray) -> pd.DataFrame:
    """Share of each diagnosis among FP, FN, weak FN and FP controls, overall and per angle, with family intervals.

    .. code-block:: python

        diagnosis_table(table.assign(diagnosis=diagnose(table)), F, draws)
    """
    m = np.vstack([np.ones(n_families), multiplicity])
    rows = []
    groups = {"FP": t["event"] == "FP", "control_FP": t["event"] == "control_FP", "FN": t["event"] == "FN",
              "weak_FN": (t["event"] == "FN") & t["weak"]}
    for angle in ("all", *sorted(t["alpha_mrad"].unique())):
        for name, mask in groups.items():
            sub = t[mask if angle == "all" else mask & (t["alpha_mrad"] == angle)]
            n = m @ np.bincount(sub["family"], minlength=n_families)
            for d in DIAGNOSES:
                k = m @ np.bincount(sub["family"], weights=(sub["diagnosis"] == d).astype(float), minlength=n_families)
                share = np.divide(k, n, out=np.full(len(n), np.nan), where=n > 0)
                rows.append({"alpha_mrad": str(angle), "event": name, "diagnosis": d, "count": int(k[0]),
                             "events": int(n[0]), "share": float(share[0]), **MT.summary_interval(share[1:])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# z sweep
# ---------------------------------------------------------------------------------------------------------------------


def z_sweep(s: Settings, data: Any, selected: pd.DataFrame, sites: pd.DataFrame, disk: Mapping[int, float]
            ) -> pd.DataFrame:
    """Scores of fixed selected predictions when only A7's ``z`` minimum changes.

    ``weak`` columns: ``original_weak`` follows the official weak references (those still accepted), ``reranked_weak``
    recomputes the weakest quartile inside the new label set. Transitions count predictions against z = 7.

    .. code-block:: python

        z_sweep(s, val, ev[ev["logit"] >= cutoff], sites, disk_radii())
    """
    e = s.v2["evaluation"]
    geometric = sites[sites["reason"].isin(["accepted", "low_z"])]
    selected = selected.sort_values(["frame", "logit", "rank"], ascending=[True, False, True]).reset_index(drop=True)
    results = {}
    for z_min in sorted({float(A7.Z_MIN), *map(float, s.r2["audit"]["z_minima"])}):
        lab = geometric[geometric["z"] >= z_min]
        table = pd.DataFrame({"frame_id": data.frames["frame_id"].to_numpy()[lab["frame"].to_numpy()],
                              "ordinal": lab.groupby("frame").cumcount().to_numpy(), "row": lab["row"].to_numpy(),
                              "col": lab["col"].to_numpy(), "I_G": lab["I_G"].to_numpy()})
        refs = MT.reference_table(table, data.frames, e["weak_percentile"], e["strong_percentile"], disk)
        refs["site"] = lab.index.to_numpy()
        ref, _ = MT.match_split(selected, refs, float(e["match_radius_px"]))
        results[z_min] = (refs, ref)
    base_refs, base = results[float(A7.Z_MIN)]
    weak_sites = set(base_refs.loc[base_refs["weak"], "site"])
    rows = []
    for z_min, (refs, ref) in results.items():
        tp = ref >= 0
        matched = np.zeros(len(refs), bool)
        matched[ref[tp]] = True
        original = refs["site"].isin(weak_sites).to_numpy()
        n_tp, n_fp, n_ref = int(tp.sum()), int((~tp).sum()), len(refs)
        rows.append({"z_min": z_min, "n_ref": n_ref, "labels_gained": len(set(refs["site"]) - set(base_refs["site"])),
                     "labels_lost": len(set(base_refs["site"]) - set(refs["site"])), "tp": n_tp, "fp": n_fp,
                     "fn": n_ref - n_tp, "fp_to_tp": int((tp & (base < 0)).sum()),
                     "tp_to_fp": int((~tp & (base >= 0)).sum()), "precision": n_tp / max(1, n_tp + n_fp),
                     "recall": n_tp / max(1, n_ref), "original_weak_n": int(original.sum()),
                     "original_weak_recall": float(matched[original].mean()) if original.any() else np.nan,
                     "reranked_weak_n": int(refs["weak"].sum()),
                     "reranked_weak_recall": float(matched[refs["weak"].to_numpy(bool)].mean()) if refs[
                         "weak"].any() else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Minimum spacing
# ---------------------------------------------------------------------------------------------------------------------


def _spacing_job(args: tuple[str, str, int, float, np.ndarray, np.ndarray]) -> dict[str, float]:
    from py4DSTEM.preprocess.utils import get_maxima_2D

    root, rel, depth, alpha, fp, refs = args
    with h5py.File(Path(root) / rel, "r") as f:
        plane = np.ascontiguousarray(f["dataPots"][:, :, depth])
    peaks = get_maxima_2D(plane, **(A7.MAXIMA_OPTIONS | {"minSpacing": 0}))
    rows, cols = peaks["x"].astype(np.float64), peaks["y"].astype(np.float64)
    z, _ = A7.significance(gaussian_filter(plane, sigma=A7.MAXIMA_OPTIONS["sigma"]), rows, cols)
    keep = A7.accepted_sites(rows, cols, z, A7.direct_beam_radius_px(alpha))
    rc = np.column_stack([rows, cols])[keep]
    extra = rc[nearest(rc, refs)[0] > 0.5]
    return {"accepted": len(refs), "removed_by_spacing": len(extra), "fp": len(fp),
            "fp_near_removed": int((nearest(fp, extra)[0] <= 2.0).sum())}


def spacing_effect(s: Settings, data: Any, ev: pd.DataFrame, refs: pd.DataFrame, cutoff: float, workers: int
                   ) -> pd.DataFrame:
    """Centers that pass z and geometry but are removed by A7's 3 px spacing, and FPs next to them (frame subset).

    .. code-block:: python

        spacing_effect(s, val, ev, refs, cutoff, 32)[["removed_by_spacing", "fp_near_removed"]].sum()
    """
    n = int(s.r2["audit"]["min_spacing_frames"])
    key = np.argsort([stream_seed("round2-spacing", 0, f) for f in data.frames["frame_id"]])
    frames = data.frames.iloc[np.sort(key[:n])]
    fp = ev[(ev["logit"] >= cutoff) & ~ev["tp"]]
    jobs = [(s.v2["paths"]["data_root"], r.rel_path, int(r.depth_index), float(r.alpha_mrad),
             fp.loc[fp["frame"] == r.frame, ["refined_row", "refined_col"]].to_numpy(np.float64),
             refs.loc[refs["frame"] == r.frame, ["row", "col"]].to_numpy(np.float64)) for r in frames.itertuples()]
    with ProcessPoolExecutor(workers) as pool:
        out = pd.DataFrame(list(pool.map(_spacing_job, jobs)))
    return pd.concat([frames[["frame_id", "alpha_mrad", "thickness_A"]].reset_index(drop=True), out], axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# Views of the same specimen at other angles
# ---------------------------------------------------------------------------------------------------------------------


def view_pairs(frames: pd.DataFrame) -> pd.DataFrame:
    """Pairs of frames of one specimen and thickness at two angles, with equality of their potential planes.

    .. code-block:: python

        view_pairs(val.frames)["identical_target"].mean()
    """
    f = frames[["frame", "uuid", "depth_index", "thickness_A", "alpha_mrad", "family", "pots_digest", "rel_path"]]
    p = f.merge(f, on=["uuid", "depth_index", "thickness_A", "family"], suffixes=("_a", "_b"))
    p = p[p["alpha_mrad_a"] != p["alpha_mrad_b"]].reset_index(drop=True)
    p["identical_target"] = p["pots_digest_a"] == p["pots_digest_b"]
    return p


def _map_agreement_job(args: tuple[str, str, str, int, float]) -> tuple[float, float]:
    root, rel_a, rel_b, depth, alpha = args
    planes = []
    for rel in (rel_a, rel_b):
        with h5py.File(Path(root) / rel, "r") as f:
            if not (np.allclose(f["qx"][()].ravel(), A7.EXPECTED_Q, atol=1e-9)
                    and np.allclose(f["qy"][()].ravel(), A7.EXPECTED_Q, atol=1e-9)):
                raise RuntimeError(f"{rel}: detector grid differs")
            planes.append(f["dataPots"][:, :, depth][geometric_mask(alpha)].astype(np.float64))
    a, b = planes
    return float(np.corrcoef(a, b)[0, 1]), float(np.abs(a - b).mean() / max(np.abs(a).mean(), 1e-30))


def map_agreement(s: Settings, pairs: pd.DataFrame, workers: int, limit: int = 240) -> pd.DataFrame:
    """Correlation and relative difference of the two potential planes on a deterministic subset of view pairs.

    .. code-block:: python

        map_agreement(s, view_pairs(val.frames), 32)["correlation"].min()
    """
    one = pairs[pairs["alpha_mrad_a"] < pairs["alpha_mrad_b"]].reset_index(drop=True)
    one = one.iloc[np.unique(np.linspace(0, len(one) - 1, min(limit, len(one))).astype(int))] if len(one) else one
    jobs = [(s.v2["paths"]["data_root"], r.rel_path_a, r.rel_path_b, int(r.depth_index),
             float(max(r.alpha_mrad_a, r.alpha_mrad_b))) for r in one.itertuples()]
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(_map_agreement_job, jobs))
    return one[["uuid", "depth_index", "alpha_mrad_a", "alpha_mrad_b", "identical_target"]].assign(
        correlation=[r[0] for r in res], relative_difference=[r[1] for r in res]).reset_index(drop=True)


def persistence(t: pd.DataFrame, pairs: pd.DataFrame, n_families: int, multiplicity: np.ndarray, radius: float = 2.0
                ) -> pd.DataFrame:
    """Share of unmatched predictions at one angle that recur, one-to-one within ``radius``, at another angle.

    Targets are the other view's unmatched predictions; the same count for the matched controls gives the chance rate.
    Only sites inside the valid geometry of both angles enter.

    .. code-block:: python

        persistence(evidence_table, view_pairs(val.frames), F, draws)
    """
    rc = t[["row", "col"]].to_numpy(np.float64)
    source = t["source"].to_numpy()
    fp = t[t["event"] == "FP"].groupby("frame").indices
    fp = {f: np.flatnonzero((t["event"] == "FP").to_numpy())[i] for f, i in fp.items()}
    ctl_rows = np.flatnonzero((t["event"] == "control_FP").to_numpy())
    ctl = {f: ctl_rows[i] for f, i in t.iloc[ctl_rows].groupby("frame").indices.items()}
    none = np.empty(0, np.int64)
    rows = []
    for (a, b), g in pairs.groupby(["alpha_mrad_a", "alpha_mrad_b"]):
        valid = geometric_mask(float(max(a, b)))
        sums = np.zeros((3, n_families))
        for r in g.itertuples():
            i, j, k = fp.get(r.frame_a, none), fp.get(r.frame_b, none), ctl.get(r.frame_a, none)
            i = i[np.isin(source[i], source[k])]                    # only predictions that have a control
            inside = [valid[tuple(np.rint(rc[x]).astype(int).T)] for x in (i, j, k)]
            ok = np.isin(source[i], source[k[inside[2]]]) & inside[0]
            i, j = i[ok], j[inside[1]]
            k = k[np.isin(source[k], source[i])]
            hits = [len(distance_order_match(rc[x], rc[j], radius)[0]) for x in (i, k)]
            sums[:, r.family] += (len(i), *hits)
        n, h, c = np.vstack([np.ones(n_families), multiplicity]) @ sums[0], np.vstack(
            [np.ones(n_families), multiplicity]) @ sums[1], np.vstack([np.ones(n_families), multiplicity]) @ sums[2]
        d = np.divide(h - c, n, out=np.full(len(n), np.nan), where=n > 0)
        rows.append({"alpha_a": int(a), "alpha_b": int(b), "frame_pairs": len(g), "unmatched_predictions": int(n[0]),
                     "persist": float(h[0] / n[0]) if n[0] else np.nan,
                     "control_persist": float(c[0] / n[0]) if n[0] else np.nan, "difference": float(d[0]),
                     **MT.summary_interval(d[1:])})
    return pd.DataFrame(rows)


def lattice_only_sites(refs: np.ndarray, strength: np.ndarray, pred: np.ndarray, reflections: pd.DataFrame,
                       geometry: np.ndarray) -> np.ndarray:
    """Reflections expected at the level of accepted references that neither A7 nor the detector lists (2 px).

    Reflections closer than 2 px to a stronger one are dropped.

    .. code-block:: python

        lattice_only_sites(ref_rc, i_g, pred_rc, reflections, geometric_mask(4.0))
    """
    gain, limit = LT.strength_calibration(refs, strength, reflections)
    if not np.isfinite(gain):
        return np.empty((0, 2))
    strong = reflections[gain * reflections["amplitude"] >= limit].sort_values("amplitude", ascending=False)
    rc = strong[["row", "col"]].to_numpy(np.float64)
    rc = rc[(rc >= 0).all(axis=1) & (rc <= 255).all(axis=1)]
    rc = rc[geometry[tuple(np.rint(rc).astype(int).T)]]
    rc = rc[(nearest(rc, refs)[0] > 2.0) & (nearest(rc, pred)[0] > 2.0)]
    kept: list[np.ndarray] = []
    for p in rc:
        if all(np.hypot(*(p - q)) > 2.0 for q in kept):
            kept.append(p)
    return np.array(kept).reshape(-1, 2)
