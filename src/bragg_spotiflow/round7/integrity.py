"""Technical checks of every open stack, registration of the three label planes and duplicate resolution.

Order: a detector-training pilot, all retained detector-training views, the registration cutoffs (frozen from retained
U detector-training views only), then the validation views. A view fails for technical reasons only; nothing here
looks at a model output, and no array is ever shifted, scaled or repaired.

.. code-block:: python

    record = run_integrity(s, workers=64)
    record["cutoffs"], record["quarantined"]
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import fft
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow.config import json_sha256, write_json
from bragg_spotiflow.data import _plane_digest, disk_radius_px
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.round4.data import check_probe
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.guard import COLUMNS as ALLOWED_COLUMNS
from bragg_spotiflow.round7.guard import ClosedData, Guard
from bragg_spotiflow.round7.settings import Settings, receipt, write_receipt

KEYS = ("dataMeas", "dataPots", "dataProbe", "qx", "qy", "thicknesses")
PAIRS = ((1, 2), (1, 4), (2, 4))
LAGS = 3
HISTOGRAM = np.linspace(0.0, 1.0, 21)
KEY = ["root_key", "child_uuid"]


# ---------------------------------------------------------------------------------------------------------------------
# One stack
# ---------------------------------------------------------------------------------------------------------------------


def check_stack(data: Mapping[str, np.ndarray], angle: int, depths: int, offset: float, ceiling: float,
                centroid_px: float) -> tuple[dict[str, Any], list[str]]:
    """Facts of one stack and the technical reasons against it. Values above one are valid; axes are never swapped.

    .. code-block:: python

        facts, reasons = check_stack(guard.read(root, rel, KEYS, "integrity"), 2, 25, 7.55e-5, 2.02, 0.02)
    """
    meas, pots, probe = data["dataMeas"], data["dataPots"], data["dataProbe"]
    facts: dict[str, Any] = {}
    reasons = [f"{k}: {data[k].dtype} {data[k].shape}" for k, shape in
               (("dataMeas", (*a7.SHAPE, depths)), ("dataPots", (*a7.SHAPE, depths)), ("dataProbe", a7.SHAPE))
               if data[k].shape != shape or data[k].dtype != np.float32]
    # qx runs along the rows and qy along the columns of the stored arrays.
    if data["qx"].shape != (256, 1, 1) or data["qy"].shape != (1, 256, 1):
        reasons.append(f"axes stored as {data['qx'].shape} and {data['qy'].shape}")
    for name in ("qx", "qy"):
        q = data[name].ravel()
        if q.shape != a7.EXPECTED_Q.shape or not np.allclose(q, a7.EXPECTED_Q, rtol=0, atol=1e-9):
            reasons.append(f"{name} differs from the nominal grid")
    if not np.array_equal(data["thicknesses"].ravel(), 20 * np.arange(1, depths + 1)):
        reasons.append("unexpected thicknesses")
    if reasons:
        return facts, reasons
    for name, stack in (("measured", meas), ("potential", pots)):
        if not np.isfinite(stack).all():
            reasons.append(f"{name} values are not finite")
        elif (stack < 0).any():
            reasons.append(f"{name} values are negative")
    try:
        facts["probe_row"], facts["probe_col"] = check_probe(probe, centroid_px)
        rows, cols = np.nonzero(probe > 0.5 * probe.max())
        facts["probe_radius_px"] = float(np.hypot(rows - 128, cols - 128).max())
        nominal = {a: disk_radius_px(a) for a in ANGLES}
        if min(ANGLES, key=lambda a: abs(nominal[a] - facts["probe_radius_px"])) != angle:
            reasons.append(f"the probe has the size of another angle ({facts['probe_radius_px']:.2f} px)")
    except ValueError as exc:
        reasons.append(str(exc))
    if reasons:
        return facts, reasons
    window = log_window(meas, offset, ceiling)
    facts |= {"probe_digest": _plane_digest(probe), "probe_sum": float(probe.sum(dtype=np.float64)),
              "meas_max": meas.max(axis=(0, 1)).tolist(), "meas_sum": meas.sum(axis=(0, 1), dtype=np.float64).tolist(),
              "clipped": (meas > ceiling).sum(axis=(0, 1)).tolist(),
              "window_histogram": np.histogram(window, HISTOGRAM)[0].tolist(),
              "empty_potential": int((pots.max(axis=(0, 1)) == 0).sum()),
              "meas_digest": [_plane_digest(meas[:, :, t]) for t in range(depths)],
              "pots_digest": [_plane_digest(pots[:, :, t]) for t in range(depths)]}
    if min(facts["meas_max"]) <= 0:
        reasons.append("an empty measured plane")
    if len(set(facts["meas_digest"])) != depths:
        reasons.append("the same measured plane at two depths")
    return facts, reasons


# ---------------------------------------------------------------------------------------------------------------------
# Registration of the three potential planes
# ---------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def common_region(margin: float) -> np.ndarray:
    """Pixels outside the 4 mrad beam and the border, both widened by ``margin``, used for every pair of angles.

    .. code-block:: python

        common_region(3)[128, 128]       # False
    """
    rows, cols = np.indices(a7.SHAPE)
    edge = np.minimum.reduce([rows, cols, a7.SHAPE[0] - 1 - rows, a7.SHAPE[1] - 1 - cols])
    far = np.hypot(rows - 128, cols - 128) > a7.direct_beam_radius_px(4.0) + margin
    return far & (edge >= a7.MAXIMA_OPTIONS["edgeBoundary"] + margin)


def _lags(product: np.ndarray) -> np.ndarray:
    full = fft.irfft2(product, a7.SHAPE)
    take = np.arange(-LAGS, LAGS + 1)
    return full[np.ix_(take, take)]


def masked_shift(first: np.ndarray, second: np.ndarray, region: np.ndarray) -> tuple[float, float, float]:
    """Shift ``(row, column)`` of ``second`` against ``first`` and the correlation there, from amplitudes in a mask.

    The normalized correlation over the fixed ``region`` of ``first`` is evaluated for shifts up to 3 px and refined
    with a parabola per axis. The central maximum and the border never enter.

    .. code-block:: python

        masked_shift(p1, np.roll(p1, 1, axis=0), common_region(3))        # (1.0, 0.0, 1.0)
    """
    a, b = np.sqrt(first.astype(np.float64)), np.sqrt(second.astype(np.float64))
    n = region.sum()
    a = np.where(region, a - a[region].mean(), 0.0)
    fa, fm, fb, fb2 = (fft.rfft2(x) for x in (a, region.astype(np.float64), b, b * b))
    cross, total, squares = (_lags(np.conj(x) * y) for x, y in ((fa, fb), (fm, fb), (fm, fb2)))
    spread = np.sqrt(np.maximum((squares - total**2 / n) * (a * a).sum(), 0.0))
    ncc = np.divide(cross, spread, out=np.zeros_like(cross), where=spread > 0)
    r, c = np.unravel_index(int(ncc.argmax()), ncc.shape)

    def refine(line: np.ndarray, k: int) -> float:
        if not 0 < k < len(line) - 1:
            return float(k - LAGS)
        curve = line[k - 1] - 2 * line[k] + line[k + 1]
        return float(k - LAGS + (0.5 * (line[k - 1] - line[k + 1]) / curve if curve < 0 else 0.0))

    return refine(ncc[:, c], int(r)), refine(ncc[r], int(c)), float(ncc[r, c])


def strong_peaks(plane: np.ndarray, region: np.ndarray, count: int) -> np.ndarray:
    """The ``count`` brightest local maxima in the region with an A7 score of at least 7, refined to subpixels.

    .. code-block:: python

        strong_peaks(pots[:, :, 12], common_region(3), 40).shape       # (n, 2), n <= 40
    """
    blur = gaussian_filter(plane, a7.MAXIMA_OPTIONS["sigma"])
    rows, cols = np.nonzero(region & (blur == maximum_filter(blur, 3)) & (blur > 0))
    order = np.argsort(-blur[rows, cols], kind="stable")[:4 * count]
    rows, cols = rows[order], cols[order]
    if not len(rows):
        return np.empty((0, 2))
    z, _ = a7.significance(blur, rows.astype(np.float64), cols.astype(np.float64))
    rows, cols = rows[z >= a7.Z_MIN][:count], cols[z >= a7.Z_MIN][:count]
    b = blur.astype(np.float64)

    def refine(minus: np.ndarray, here: np.ndarray, plus: np.ndarray) -> np.ndarray:
        curve = minus - 2 * here + plus
        return np.divide(0.5 * (minus - plus), curve, out=np.zeros_like(here), where=curve < 0)

    return np.column_stack([rows + refine(b[rows - 1, cols], b[rows, cols], b[rows + 1, cols]),
                            cols + refine(b[rows, cols - 1], b[rows, cols], b[rows, cols + 1])])


def register_pair(first: np.ndarray, second: np.ndarray, peaks: Sequence[np.ndarray], cfg: Mapping[str, Any]
                  ) -> dict[str, float]:
    """Shift estimate and distances between the strong peaks of two planes of one depth.

    Each of the brightest peaks of the first plane is paired with the nearest of the (twice as many) brightest peaks
    of the second. Too few peaks leave the depth unassessed.

    .. code-block:: python

        register_pair(p1, p2, (strong_peaks(p1, region, 80), strong_peaks(p2, region, 80)), cfg)["displacement_px"]
    """
    here, there = peaks[0][:cfg["strong_peaks"]], peaks[1][:2 * cfg["strong_peaks"]]
    row, col, ncc = masked_shift(first, second, common_region(cfg["margin_px"]))
    out = {"shift_row": row, "shift_col": col, "correlation": ncc, "peaks": len(here),
           "assessed": min(len(here), len(there)) >= cfg["min_peaks"], "displacement_px": np.nan,
           "displacement_p90_px": np.nan, "within_1px": np.nan, "peak_shift_row": np.nan, "peak_shift_col": np.nan}
    if out["assessed"]:
        distance, index = cKDTree(there).query(here)
        delta = there[index] - here
        near = distance <= 5.0
        out |= {"displacement_px": float(np.median(distance)), "displacement_p90_px": float(np.quantile(distance, .9)),
                "within_1px": float((distance <= 1.0).mean())}
        if near.any():
            out |= {"peak_shift_row": float(np.median(delta[near, 0])),
                    "peak_shift_col": float(np.median(delta[near, 1]))}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# One view, in a worker
# ---------------------------------------------------------------------------------------------------------------------

WORKER: dict[str, Any] = {}


def start_worker(s: Settings, which: str) -> None:
    """Give a worker process its own allow-list; the list decides what it can open.

    .. code-block:: python

        ProcessPoolExecutor(8, initializer=start_worker, initargs=(s, "scan"))
    """
    WORKER.update(s=s, guard=Guard.load(s, which))


def inspect_view(item: tuple[str, str, Sequence[tuple[int, str]]]) -> dict[str, Any]:
    """Check the three stacks of one view, register its planes and digest it. A view that cannot be read fails.

    .. code-block:: python

        inspect_view(("rotated_main", child, [(1, rel1), (2, rel2), (4, rel4)]))["reasons"]
    """
    s, guard = WORKER["s"], WORKER["guard"]
    root_key, child, files = item
    cfg, depths, inputs = s.r7["integrity"], int(s.v2["data"]["n_depths"]), s.v2["inputs"]
    reg = cfg["registration"]
    view: dict[str, Any] = {"root_key": root_key, "child_uuid": child}
    stacks, planes, reasons, potentials = [], [], [], {}
    signature = np.zeros((len(cfg["near_duplicate"]["depth_indices"]), cfg["near_duplicate"]["side"]**2), np.float32)
    for angle, rel in files:
        row: dict[str, Any] = {"root_key": root_key, "child_uuid": child, "alpha_mrad": angle, "rel_path": rel}
        try:
            data, digest = guard.read_hashed(root_key, rel, KEYS, "integrity")
        except ClosedData:                                     # also an OSError, but it must stop the run
            raise
        except (OSError, KeyError) as exc:
            reasons.append(f"{angle} mrad: unreadable ({type(exc).__name__}: {exc})")
            stacks.append(row)
            continue
        facts, found = check_stack(data, angle, depths, float(inputs["log_offset"]), float(inputs["log_ceiling"]),
                                   cfg["probe_centroid_px"])
        reasons += [f"{angle} mrad: {r}" for r in found]
        planes += [{"root_key": root_key, "child_uuid": child, "alpha_mrad": angle, "depth_index": t,
                    "meas_digest": m, "pots_digest": p, "meas_max": x, "meas_sum": total, "clipped": k}
                   for t, (m, p, x, total, k) in enumerate(zip(*(facts.pop(c, []) for c in (
                       "meas_digest", "pots_digest", "meas_max", "meas_sum", "clipped")), strict=True))]
        stacks.append(row | facts | {"file_sha256": digest})
        if found:
            continue
        potentials[angle] = data["dataPots"]
        if angle == ANGLES[0]:
            signature = view_signature(data["dataMeas"], cfg["near_duplicate"], inputs)
    pairs = []
    if len(potentials) == len(ANGLES):
        region = common_region(reg["margin_px"])
        for t in range(depths):
            maps = {a: np.ascontiguousarray(potentials[a][:, :, t]) for a in ANGLES}
            peaks = {a: strong_peaks(maps[a], region, 2 * reg["strong_peaks"]) for a in ANGLES}
            for a, b in PAIRS:
                pairs.append({"root_key": root_key, "child_uuid": child, "depth_index": t, "pair": f"{a}-{b}",
                              **register_pair(maps[a], maps[b], (peaks[a], peaks[b]), reg)})
    digests = [p["meas_digest"] + p["pots_digest"] for p in planes]
    view |= {"reasons": reasons, "signature": signature,
             "view_digest": hashlib.sha256("".join(digests).encode()).hexdigest()}
    return {"view": view, "stacks": stacks, "planes": planes, "pairs": pairs}


def view_signature(meas: np.ndarray, cfg: Mapping[str, Any], inputs: Mapping[str, Any]) -> np.ndarray:
    """Coarse, centered and normalized copies of two measured planes without the beam, to find near-duplicate views.

    .. code-block:: python

        view_signature(stack, {"depth_indices": [11, 23], "side": 64}, s.v2["inputs"]) @ other.T
    """
    side, block = cfg["side"], 256 // cfg["side"]
    out = []
    for t in cfg["depth_indices"]:
        plane = np.where(common_region(0), log_window(meas[:, :, t], inputs["log_offset"], inputs["log_ceiling"]), 0.0)
        small = plane.reshape(side, block, side, block).mean(axis=(1, 3)).ravel()
        small = small - small.mean()
        out.append(small / max(np.linalg.norm(small), 1e-12))
    return np.stack(out).astype(np.float32)


def scan_views(s: Settings, table: pd.DataFrame, workers: int, which: str = "scan") -> dict[str, Any]:
    """Inspect the views of an allow-list table in parallel; returns the tables of stacks, planes, pairs and views.

    .. code-block:: python

        scan_views(s, allowed[allowed.role == "detector"], workers=64)["views"]
    """
    items = [(root, child, sorted(zip(g["alpha_mrad"].tolist(), g["rel_path"], strict=True)))
             for (root, child), g in table.groupby(KEY, sort=True)]
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(s, which)) as pool:
        results = list(pool.map(inspect_view, items, chunksize=2))
    views = pd.DataFrame([{k: v for k, v in r["view"].items() if k not in ("reasons", "signature")}
                          | {"reasons": "; ".join(r["view"]["reasons"])} for r in results])
    facts = table.drop_duplicates(KEY)[[*KEY, "role", "parent_uuid", "family_id", "kind"]]
    views = views.merge(facts, on=KEY, validate="one_to_one")
    return {"views": views, "signatures": np.stack([r["view"]["signature"] for r in results]),
            **{k: pd.DataFrame([row for r in results for row in r[k]]) for k in ("stacks", "planes", "pairs")}}


# ---------------------------------------------------------------------------------------------------------------------
# Registration summary and cutoffs
# ---------------------------------------------------------------------------------------------------------------------


def registration_summary(pairs: pd.DataFrame, views: pd.DataFrame) -> pd.DataFrame:
    """Per view the largest median shift and median peak displacement over the three angle pairs, and assessed depths.

    .. code-block:: python

        registration_summary(scan["pairs"], scan["views"])[["shift_px", "displacement_px"]].max()
    """
    good = pairs[pairs["assessed"]]
    med = good.groupby([*KEY, "pair"]).agg(row=("shift_row", "median"), col=("shift_col", "median"),
                                          displacement_px=("displacement_px", "median"),
                                          depths=("depth_index", "size")).reset_index()
    med["shift_px"] = np.hypot(med["row"], med["col"])
    # The pair with the fewest assessed depths limits what is known about the view.
    out = med.groupby(KEY).agg(shift_px=("shift_px", "max"), displacement_px=("displacement_px", "max"),
                               assessed_depths=("depths", "min"), assessed_pairs=("pair", "size")).reset_index()
    out.loc[out["assessed_pairs"] < len(PAIRS), "assessed_depths"] = 0
    out = views[[*KEY, "kind", "role"]].merge(out.drop(columns="assessed_pairs"), on=KEY, how="left")
    return out.assign(assessed_depths=out["assessed_depths"].fillna(0).astype(int))


def freeze_cutoffs(summary: pd.DataFrame, pairs: pd.DataFrame, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Registration cutoffs from the retained U detector-training views, and coherent shifts of any kind.

    .. code-block:: python

        freeze_cutoffs(summary, scan["pairs"], cfg)["shift_px"]        # 0.5 when U is well registered
    """
    u = summary[(summary["kind"] == "U") & (summary["role"] == "detector")
                & (summary["assessed_depths"] >= cfg["min_depths"])]
    if not len(u):
        raise Blocked("no original detector-training view can be used to freeze the registration cutoffs")

    def cutoff(values: pd.Series) -> float:
        return float(min(cfg["ceiling_px"], max(cfg["floor_px"], values.max())))

    named = pairs[pairs["assessed"]].merge(summary[[*KEY, "kind"]], on=KEY)
    coherent = named.groupby(["kind", "pair"])[["shift_row", "shift_col", "peak_shift_row", "peak_shift_col"]].median()
    coherent = coherent.reset_index()
    largest = float(np.nanmax(np.abs(coherent[["shift_row", "shift_col", "peak_shift_row", "peak_shift_col"]]
                                     .to_numpy())))
    return {"shift_px": cutoff(u["shift_px"]), "displacement_px": cutoff(u["displacement_px"]), "views": len(u),
            "views_sha256": json_sha256(sorted(u["child_uuid"])), "largest_u": {
                k: float(u[k].max()) for k in ("shift_px", "displacement_px")},
            "coherent": coherent.to_dict("records"), "largest_coherent_px": largest,
            "min_depths": int(cfg["min_depths"])}


def registration_failures(summary: pd.DataFrame, cutoffs: Mapping[str, Any]) -> pd.Series:
    """The reason of every view that exceeds a frozen cutoff, else empty text. Unassessed views pass and are flagged.

    .. code-block:: python

        registration_failures(summary, cutoffs).ne("").sum()
    """
    judged = summary["assessed_depths"] >= cutoffs["min_depths"]
    shift = judged & (summary["shift_px"] > cutoffs["shift_px"])
    peaks = judged & (summary["displacement_px"] > cutoffs["displacement_px"])
    text = np.where(shift, "the angle planes are shifted", np.where(peaks, "the strong peaks of the angles differ", ""))
    return pd.Series(text, index=summary.index)


# ---------------------------------------------------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------------------------------------------------


def resolve_duplicates(planes: pd.DataFrame, views: pd.DataFrame) -> pd.DataFrame:
    """Views that repeat a measured plane of another view, with their outcome: ``duplicate`` or ``conflict``.

    Copies in two roles, and copies whose three label planes differ, are conflicts and all their views are dropped.
    Among true copies the original view is kept, then the first UUID.

    .. code-block:: python

        resolve_duplicates(scan["planes"], scan["views"])        # empty if every measured plane is unique
    """
    columns = [*KEY, "outcome", "copy_of", "planes"]
    seen = planes.merge(views[[*KEY, "kind", "role"]], on=KEY)
    seen["view"] = seen["root_key"] + "/" + seen["child_uuid"]
    # The label of a frame comes from the three potential planes of its view and depth.
    label = seen.sort_values("alpha_mrad").groupby(["view", "depth_index"])["pots_digest"].agg("".join)
    seen["label"] = [label[k] for k in zip(seen["view"], seen["depth_index"], strict=True)]
    shared = seen[seen.groupby("meas_digest")["view"].transform("nunique") > 1]
    if shared.empty:
        return pd.DataFrame(columns=columns)
    seen_order = shared.assign(first=shared["kind"] != "U").sort_values(["first", "child_uuid", "root_key"])
    outcome: dict[str, tuple[str, str]] = {}
    for _, group in seen_order.groupby("meas_digest", sort=True):
        members = list(dict.fromkeys(group["view"]))
        conflict = group["role"].nunique() > 1 or group["label"].nunique() > 1
        for view in members if conflict else members[1:]:
            if outcome.get(view, ("",))[0] != "conflict":
                outcome[view] = ("conflict" if conflict else "duplicate", members[0])
    count = shared.groupby("view").size()
    rows = [{"root_key": v.split("/")[0], "child_uuid": v.split("/")[1], "outcome": o, "copy_of": c,
             "planes": int(count[v])} for v, (o, c) in sorted(outcome.items())]
    return pd.DataFrame(rows, columns=columns)


def near_duplicates(signatures: np.ndarray, views: pd.DataFrame, correlation: float) -> pd.DataFrame:
    """Similarity of every two views of one parent, whether their zone directions are parallel, and the candidates.

    A candidate is only reported (and left out in a sensitivity analysis). Parallel indices alone prove nothing.

    .. code-block:: python

        near_duplicates(signatures, views, 0.999).query("candidate")
    """
    rows = []
    child, kind, axis = (views[c].to_numpy() for c in ("child_uuid", "kind", "direction"))
    for parent, index in views.groupby("parent_uuid", sort=True).indices.items():
        for i, j in combinations(sorted(index, key=lambda k: (kind[k] != "U", child[k])), 2):
            r = float((signatures[i] * signatures[j]).sum(axis=1).min())
            rows.append({"parent_uuid": parent, "first": child[i], "second": child[j], "kinds": kind[i] + kind[j],
                         "parallel": bool(axis[i]) and axis[i] == axis[j], "correlation": r,
                         "candidate": r > correlation})
    return pd.DataFrame(rows, columns=["parent_uuid", "first", "second", "kinds", "parallel", "correlation",
                                       "candidate"])


# ---------------------------------------------------------------------------------------------------------------------
# Pilot and the step
# ---------------------------------------------------------------------------------------------------------------------


def stable_key(*parts: Any) -> str:
    """SHA-256 of the parts joined by ``|``: the ordering used for every deterministic choice of this round.

    .. code-block:: python

        stable_key("r7-view-v1", parent, "Z", child)
    """
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def pilot_views(views: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Detector-training views for the pilot: every system and kind by hash, and both views of some parallel zones.

    .. code-block:: python

        pilot_views(views[views.reason == ""], cfg)[["system", "kind"]].value_counts()
    """
    v = views[views["role"] == "detector"].copy()
    v["key"] = [stable_key(cfg["text"], c) for c in v["child_uuid"]]
    v = v.sort_values("key")
    chosen = [v.groupby(["system", "kind"]).head(cfg["views_per_system_and_kind"])]
    zones = v[v["kind"] == "Z"]
    same = zones[zones.duplicated(["parent_uuid", "direction"], keep=False)]
    for parent in same["parent_uuid"].drop_duplicates().head(cfg["parallel_parents"]):
        group = same[same["parent_uuid"] == parent]
        chosen.append(group[group["direction"] == group["direction"].iloc[0]].head(2))
    return pd.concat(chosen).drop_duplicates(KEY).drop(columns="key").reset_index(drop=True)


def structure_evidence(s: Settings, views: pd.DataFrame, sample: int = 50) -> dict[str, Any]:
    """Whether written structures of rotated views exist, checked by path only on a fixed sample.

    .. code-block:: python

        structure_evidence(s, views)["found"]        # 0: the archive holds none
    """
    from bragg_spotiflow.round7.census import read_catalog

    catalog = read_catalog(s.root("unrotated_main") / s.r7["data"]["rotation_catalog"]).set_index("uuid")
    rotated = views[views["kind"] != "U"]
    chosen = sorted(rotated["child_uuid"], key=lambda c: stable_key("r7-structure-v1", c))[:sample]
    found = 0
    for child in chosen:
        rel = str(catalog.loc[child, "structure_save_name"]).removeprefix("/data/")
        found += any((s.root(k) / rel).is_file() for k in s.r7["data"]["roots"])
    return {"checked": len(chosen), "found": found,
            "statement": "Views are described by their archive category only. Requested zone directions, beam "
                         "directions and written cells of rotated views are not verified."}


def frozen_digests(s: Settings, planes: pd.DataFrame) -> int:
    """How many planes of original views differ from the digests recorded when Rounds 2 to 6 used them.

    .. code-block:: python

        frozen_digests(s, scan["planes"])       # 0
    """
    old = pd.read_parquet(s.layout.manifest_path, columns=["uuid", "alpha_mrad", "depth_index", "meas_digest",
                                                           "pots_digest"])
    ours = planes[planes["root_key"] == "unrotated_main"]
    j = ours.merge(old, left_on=["child_uuid", "alpha_mrad", "depth_index"],
                   right_on=["uuid", "alpha_mrad", "depth_index"], how="left", suffixes=("", "_old"),
                   validate="one_to_one")
    return int(((j["meas_digest"] != j["meas_digest_old"]) | (j["pots_digest"] != j["pots_digest_old"])).sum())


def run_pilot(s: Settings, views: pd.DataFrame, allowed: pd.DataFrame, workers: int) -> dict[str, Any]:
    """Check the pilot views first, so that a systematic problem stops the job after a minute instead of an hour.

    .. code-block:: python

        run_pilot(s, usable, allowed, workers=8)["failed"]
    """
    cfg = s.r7["integrity"]
    chosen = pilot_views(views, cfg["pilot"])
    scan = scan_views(s, allowed.merge(chosen[KEY], on=KEY), min(workers, len(chosen)))
    summary = registration_summary(scan["pairs"], scan["views"]) if len(scan["pairs"]) else pd.DataFrame()
    record = {"views": len(chosen), "failed": int((scan["views"]["reasons"] != "").sum()),
              "by_group": chosen.groupby(["system", "kind"]).size().reset_index(name="views").to_dict("records"),
              "reasons": scan["views"].loc[scan["views"]["reasons"] != "",
                                           ["child_uuid", "reasons"]].to_dict("records"),
              "largest_shift_px": None if summary.empty else float(summary["shift_px"].max()),
              "largest_displacement_px": None if summary.empty else float(summary["displacement_px"].max())}
    write_table(s.layout.manifest / "pilot.parquet", chosen.merge(scan["views"][[*KEY, "reasons"]], on=KEY))
    write_json(s.layout.manifest / "pilot.json", record)
    if record["failed"] > cfg["pilot_failures"] * len(chosen):
        raise Blocked(f"{record['failed']} of {len(chosen)} pilot views fail the technical checks: {record['reasons']}")
    return record


def _join(scans: Iterable[Mapping[str, Any]], name: str) -> pd.DataFrame:
    return pd.concat([x[name] for x in scans], ignore_index=True)


def run_integrity(s: Settings, workers: int) -> dict[str, Any]:
    """Scan all retained open views and write their eligibility, digests, registration and duplicate tables.

    Raises
    ------
    Blocked
        For a failed pilot, coherent shifts, changed original files, or conflicts between the two roles.

    .. code-block:: python

        run_integrity(s, workers=64)["eligible"]
    """
    done = receipt(s, "integrity", hashes=True)
    if done is not None:
        return done["record"]
    if receipt(s, "census") is None:
        raise Blocked("the census is missing or stale")
    out, cfg = s.layout.manifest, s.r7["integrity"]
    allowed = pd.read_parquet(out / "allowed_scan.parquet")
    views = pd.read_parquet(out / "views.parquet")
    usable = views[views["reason"] == ""]
    pilot = run_pilot(s, usable, allowed, workers)
    detector = scan_views(s, allowed[allowed["role"] == "detector"], workers)
    summary = registration_summary(detector["pairs"], detector["views"])
    cutoffs = freeze_cutoffs(summary, detector["pairs"], cfg["registration"])
    write_json(out / "integrity_cutoffs.json", cutoffs)          # before the first validation stack is opened
    if cutoffs["largest_coherent_px"] > cfg["registration"]["coherent_px"]:
        raise Blocked(f"a coherent shift of {cutoffs['largest_coherent_px']:.3f} px between angle planes")
    validation = scan_views(s, allowed[allowed["role"] == "validation"], workers)
    scans = (detector, validation)
    planes, scanned = _join(scans, "planes"), _join(scans, "views")
    summary = pd.concat([summary, registration_summary(validation["pairs"], validation["views"])], ignore_index=True)
    changed = frozen_digests(s, planes)
    summary["registration"] = registration_failures(summary, cutoffs)
    # A view that failed is out already. Its planes, for example two empty ones, are no evidence of a copy.
    duplicates = resolve_duplicates(planes, scanned[scanned["reasons"] == ""])
    scanned = scanned.merge(summary.drop(columns=["kind", "role"]), on=KEY, validate="one_to_one")
    scanned = scanned.merge(duplicates[[*KEY, "outcome", "copy_of"]], on=KEY, how="left", validate="one_to_one")
    scanned["technical"] = [";".join(t for t in (("technical" if r else ""), ("registration" if g else ""), o) if t)
                            for r, g, o in zip(scanned["reasons"], scanned["registration"],
                                               scanned["outcome"].fillna(""), strict=True)]
    scanned = scanned.merge(usable[[*KEY, "direction"]], on=KEY, validate="one_to_one")
    signatures = np.concatenate([x["signatures"] for x in scans])
    near = near_duplicates(signatures, scanned, cfg["near_duplicate"]["correlation"])
    eligible = scanned[scanned["technical"] == ""]
    across = duplicates[duplicates["outcome"] == "conflict"] if len(duplicates) else duplicates
    stacks = _join(scans, "stacks")
    tables = {"integrity": scanned, "stack_checks": stacks, "planes": planes, "registration": _join(scans, "pairs"),
              "duplicates": duplicates, "near_duplicates": near,
              "allowed_eligible": allowed.merge(eligible[KEY], on=KEY)[ALLOWED_COLUMNS]}
    outputs = [write_table(out / f"{k}.parquet", v) for k, v in tables.items()]
    good = stacks.merge(eligible[KEY], on=KEY)
    kinds = scanned.set_index("child_uuid")["kind"]
    histogram = pd.DataFrame({"kind": good["child_uuid"].map(kinds), "alpha_mrad": good["alpha_mrad"],
                              **{f"bin_{i:02d}": [h[i] for h in good["window_histogram"]] for i in range(20)}})
    clipped = planes.merge(eligible[[*KEY, "kind", "role"]], on=KEY)
    clipped = clipped.groupby(["role", "kind", "alpha_mrad"]).agg(
        frames=("clipped", "size"), frames_clipped=("clipped", lambda c: int((c > 0).sum())),
        pixels_clipped=("clipped", "sum"), brightest=("meas_max", "max")).reset_index()
    clipped["fraction_clipped"] = clipped["pixels_clipped"] / (clipped["frames"] * 65536)
    record = {"scanned": len(scanned), "eligible": len(eligible), "quarantined": scanned.loc[
        scanned["technical"] != "", [*KEY, "role", "kind", "technical", "reasons"]].to_dict("records"),
              "pilot": pilot, "cutoffs": cutoffs, "duplicate_views": len(duplicates), "conflicts": len(across),
              "near_duplicate_candidates": int(near["candidate"].sum()),
              "parallel_zone_pairs": int(near["parallel"].sum()),
              "largest_parallel_correlation": float(near.loc[near["parallel"], "correlation"].max())
              if near["parallel"].any() else None,
              "unassessed_views": int((scanned["assessed_depths"] < cutoffs["min_depths"]).sum()),
              "changed_original_planes": changed, "structures": structure_evidence(s, usable),
              "window": {"offset": float(s.v2["inputs"]["log_offset"]), "ceiling": float(s.v2["inputs"]["log_ceiling"]),
                         "provenance": "historical constants of Round 2, not fitted in this round",
                         "clipping": clipped.to_dict("records"),
                         "histogram": histogram.groupby(["kind", "alpha_mrad"]).sum().reset_index().to_dict("records")}}
    write_json(out / "integrity.json", record)
    problems = []
    if changed:
        problems.append(f"{changed} original planes differ from the frozen manifest")
    if len(across):
        problems.append(f"{len(across)} views share a measured plane across roles or with another label")
    if problems:
        raise Blocked("; ".join(problems))
    write_receipt(s, "integrity", "prepare", [*outputs, out / "integrity.json", out / "integrity_cutoffs.json"], record)
    return record


__all__ = ["KEY", "PAIRS", "check_stack", "common_region", "freeze_cutoffs", "inspect_view", "masked_shift",
           "near_duplicates", "pilot_views", "registration_failures", "registration_summary", "resolve_duplicates",
           "run_integrity", "run_pilot", "scan_views", "stable_key", "start_worker", "strong_peaks", "view_signature"]
