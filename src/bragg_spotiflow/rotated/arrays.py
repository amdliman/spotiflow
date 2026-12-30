"""Parts of the study, their A8 labels and their input windows, as flat arrays in one frame order per part.

``train`` holds every eligible zone and free view of the detector-training parents, each exactly once: the sampler
cycles through them and the calibration uses each frame once. ``primary`` holds one zone and one free view per scoring
parent, chosen by the ``r7-view-v1`` order: validation parents in Run 1, historical test parents in Run 2. A label
comes from the three ``dataPots`` planes of the same view and depth. No original view is read, so there is no
comparison with archived labels here; the rule itself is the pinned A8 code.

.. code-block:: python

    prepare_labels(s, workers=128); prepare_inputs(s, workers=32)
    load_part(s, "train").window(0).shape        # (256, 256)
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow.a8.training_cache import LabelCache
from bragg_spotiflow.config import sha256_file, write_json
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.rotated.integrity import start_worker
from bragg_spotiflow.rotated.settings import ARCHIVE, KINDS, Study, finished, receipt, write_receipt
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round7 import arrays as A7
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.integrity import KEY, stable_key
from bragg_spotiflow.round7.panels import FRAME_COLUMNS, frame_ids

PARTS = {"compare": ("train", "primary"), "confirm": ("primary",)}


def choose_views(views: pd.DataFrame, text: str) -> pd.DataFrame:
    """Rank and part of every eligible view.

    Views of a parent and kind are ordered by ``SHA-256("<text>|parent|kind|child")``, then UUID. A parent needs both
    kinds; nothing replaces a missing one. Training parents give all their views, scoring parents the first of each
    kind.

    .. code-block:: python

        choose_views(eligible, "r7-view-v1")["part"].value_counts()
    """
    v = views.reset_index(drop=True).copy()
    v["view_key"] = [stable_key(text, p, k, c) for p, k, c in zip(v["parent_uuid"], v["kind"], v["child_uuid"],
                                                                  strict=True)]
    v = v.sort_values(["parent_uuid", "kind", "view_key", "child_uuid"], ignore_index=True)
    v["view_rank"] = v.groupby(["parent_uuid", "kind"]).cumcount()
    v["matched"] = v.groupby("parent_uuid")["kind"].transform("nunique") == len(KINDS)
    training = v["role"] == "detector"
    v["part"] = np.select([~v["matched"], training, v["view_rank"] == 0], ["unmatched_parent", "train", "primary"],
                          "extra_view")
    return v


def part_frames(chosen: pd.DataFrame, allowed: pd.DataFrame, planes: pd.DataFrame, part: str, depths: int
                ) -> pd.DataFrame:
    """One row per frame of a part, ordered by parent, kind (Z, F), view, angle and depth.

    ``frame`` is the position in every cache and table of the part; ``family`` indexes its sorted families.

    Raises
    ------
    Blocked
        If a view lacks one of its three aligned angles or a depth, or a frame occurs twice.

    .. code-block:: python

        part_frames(chosen, allowed, planes, "primary", 25).shape
    """
    views = chosen[chosen["part"] == part]
    stacks = views[[*KEY, "system", "formula", "matched", "view_rank"]].merge(allowed, on=KEY, validate="one_to_many")
    angles = stacks.groupby("child_uuid")["alpha_mrad"].agg(lambda a: tuple(sorted(a)))
    if len(angles) != len(views) or any(a != ANGLES for a in angles):
        raise Blocked(f"the {part} part has views without exactly one stack per angle")
    stacks["sim_id"] = stacks["rel_path"].str.split("/").str[1].str.removesuffix("_training.h5")
    frames = stacks.merge(planes[[*KEY, "alpha_mrad", "depth_index", "meas_digest", "pots_digest", "meas_max",
                                  "clipped"]], on=[*KEY, "alpha_mrad"], validate="one_to_many")
    if len(frames) != depths * len(stacks):
        raise Blocked(f"the {part} part misses depths")
    frames["order"] = frames["kind"].map({k: i for i, k in enumerate(KINDS)})
    frames = frames.sort_values(["parent_uuid", "order", "view_rank", "alpha_mrad", "depth_index"], ignore_index=True)
    families = {f: i for i, f in enumerate(sorted(frames["family_id"].unique()))}
    frames["frame"], frames["thickness_A"] = np.arange(len(frames)), 20 * (frames["depth_index"] + 1)
    frames["family"] = frames["family_id"].map(families).astype(np.int64)
    frames["frame_id"] = frame_ids(frames)
    if frames["frame_id"].duplicated().any() or frames["meas_digest"].duplicated().any():
        raise Blocked(f"repeated frames in the {part} part")
    return frames[[*FRAME_COLUMNS, "role", "view_rank"]]


def reconcile_primary(s: Study, chosen: pd.DataFrame) -> dict[str, Any]:
    """Compare the primary validation views with the zone and free views that Round 7 verified and used.

    Raises
    ------
    Blocked
        If a view differs. Nothing is borrowed from another role to repair a difference.

    .. code-block:: python

        reconcile_primary(s, chosen)["agree"]        # 74
    """
    known = s.cfg["data"]["round7_primary"]
    ours = set(zip(*(chosen.loc[chosen["part"] == "primary", c] for c in ("parent_uuid", "kind", "child_uuid")),
                   strict=True))
    if known is None:
        return {"compared": False, "views": len(ours)}
    path = s.layout.root.parent / known["file"]
    if not path.is_file() or sha256_file(path) != known["sha256"]:
        raise Blocked(f"the primary views of Round 7 at {path} are missing or changed")
    old = pd.read_parquet(path, columns=["parent_uuid", "kind", "child_uuid"]).drop_duplicates()
    theirs = set(old[old["kind"].isin(KINDS)].itertuples(index=False, name=None))
    if ours != theirs:
        raise Blocked(f"{len(ours - theirs)} primary views are new and {len(theirs - ours)} of Round 7 are missing")
    return {"compared": True, "agree": len(ours), "sha256": known["sha256"]}


def _label_views(s: Study, views: pd.DataFrame, allowed: pd.DataFrame, planes: pd.DataFrame, workers: int
                 ) -> list[dict[str, Any]]:
    """Label views in parallel with the pinned rule; every plane is compared with its digest of the integrity scan."""
    for name in ("sites", "ignore"):
        (s.layout.references / name).mkdir(parents=True, exist_ok=True)
    here = planes.merge(views[KEY], on=KEY).sort_values("depth_index")
    digests = here.groupby([*KEY, "alpha_mrad"])["pots_digest"].agg(list)
    items = [(r, c, sorted(zip(g["alpha_mrad"].tolist(), g["rel_path"], strict=True)),
              {a: digests[r, c, a] for a in ANGLES})
             for (r, c), g in allowed.merge(views[KEY], on=KEY).groupby(KEY, sort=True)]
    with ProcessPoolExecutor(min(workers, len(items)), initializer=start_worker, initargs=(s, "eligible")) as pool:
        return list(pool.map(A7.label_view, items, chunksize=1))


def check_expected(observed: Mapping[str, int], expected: Mapping[str, int]) -> None:
    """Compare counts with the audited ones of the configuration.

    Raises
    ------
    Blocked
        On any difference, before anything is fitted.

    .. code-block:: python

        check_expected({"primary_Z": 2775}, s.cfg["data"]["expected"])
    """
    wrong = {k: (expected[k], v) for k, v in observed.items() if k in expected and expected[k] != v}
    if wrong:
        raise Blocked(f"counts differ from the audited ones (expected, found): {wrong}")


def prepare_labels(s: Study, workers: int) -> dict[str, Any]:
    """Choose the views, label them and write frame tables, exclusions and label arrays.

    A view that cannot be labelled at every depth leaves the eligible set and the choice is repeated by the same rule.

    .. code-block:: python

        prepare_labels(s, workers=128)["parts"]["train"]["views"]        # 2138
    """
    done = receipt(s, "labels", hashes=True)
    if done is not None:
        return done["record"]
    finished(s, "integrity")
    out, depths = s.layout.manifest, int(s.v2["data"]["n_depths"])
    scanned, planes, allowed = (pd.read_parquet(out / f"{k}.parquet") for k in ("integrity", "planes",
                                                                                "allowed_eligible"))
    failed: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    while True:
        good = scanned[(scanned["technical"] == "") & ~scanned["child_uuid"].isin(failed)]
        chosen = choose_views(good, s.cfg["data"]["text"])
        need = chosen[chosen["part"].isin(PARTS[s.mode]) & ~chosen["child_uuid"].isin(results)]
        if need.empty:
            break
        for r in _label_views(s, need, allowed, planes, workers):
            results[r["child_uuid"]] = r
            if r["failures"]:
                failed[r["child_uuid"]] = "; ".join(r["failures"])
    counts = pd.DataFrame([c for r in results.values() if not r["failures"] for c in r["counts"]])
    outputs, tables = [], {}
    record: dict[str, Any] = {"parts": {}, "label_failures": failed}
    for part in PARTS[s.mode]:
        if not (chosen["part"] == part).any():
            raise Blocked(f"no parent with both kinds of view is left in {part}")
        frames = part_frames(chosen, allowed, planes, part, depths)
        frames = frames.merge(counts, on=["child_uuid", "depth_index", "alpha_mrad"], validate="one_to_one")
        tables[part] = frames = frames.sort_values("frame", ignore_index=True)
        outputs += [write_table(out / f"{part}.parquet", frames),
                    *A7.write_label_arrays(s, part, frames, min(workers, 32))]
        record["parts"][part] = {
            "frames": len(frames), "views": int(frames["child_uuid"].nunique()),
            "parents": int(frames["parent_uuid"].nunique()), "families": int(frames["family_id"].nunique()),
            **{f"views_{k}": int(frames.loc[frames["kind"] == k, "child_uuid"].nunique()) for k in KINDS},
            "peaks": int(frames["peaks"].sum()), "unresolved": int(frames["unresolved"].sum()),
            "frame_order_sha256": frame_order_sha256(frames)}
    if s.mode == "compare":
        record["round7"] = reconcile_primary(s, chosen)
        n = record["parts"]
        check_expected({"train_parents": n["train"]["parents"], "train_families": n["train"]["families"],
                        "primary_parents": n["primary"]["parents"], "primary_families": n["primary"]["families"],
                        **{f"primary_{k}": int((tables["primary"]["kind"] == k).sum()) for k in KINDS}},
                       s.cfg["data"]["expected"])
        if set(tables["train"]["family_id"]) & set(tables["primary"]["family_id"]):
            raise Blocked("a family occurs in detector training and validation")
    outputs.append(write_table(out / "exclusions.parquet", exclusions(s, chosen, scanned, failed)))
    write_json(out / "labels.json", record)
    write_receipt(s, "labels", "prepare", [*outputs, out / "labels.json"], record, after=["integrity"])
    return record


def exclusions(s: Study, chosen: pd.DataFrame, scanned: pd.DataFrame, failed: Mapping[str, str]) -> pd.DataFrame:
    """Every catalogued zone and free view with the part that uses it or all reasons against it.

    .. code-block:: python

        exclusions(s, chosen, scanned, {}).groupby(["role", "kind", "outcome"]).size()
    """
    views = pd.read_parquet(s.layout.manifest / "views.parquet")
    technical = scanned.set_index("child_uuid")["technical"]
    part = chosen.set_index("child_uuid")["part"]
    later = [";".join(x for x in (technical.get(c, ""), "label_failure" if c in failed else "") if x)
             for c in views["child_uuid"]]
    outcome = [";".join(x for x in (r, t) if x) or part.get(c, "") for r, t, c in
               zip(views["reason"], later, views["child_uuid"], strict=True)]
    columns = ["child_uuid", "kind", "parent_uuid", "family_id", "role", "system"]
    return views[columns].assign(outcome=outcome)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


def prepare_inputs(s: Study, workers: int) -> dict[str, Any]:
    """Write the fixed log windows of all parts once, from verified planes, in the frame order of the labels.

    .. code-block:: python

        prepare_inputs(s, workers=32)["parts"]["train"]["bytes"]
    """
    done = receipt(s, "inputs")
    if done is not None:
        return done["record"]
    finished(s, "labels")
    tables = {p: pd.read_parquet(s.layout.manifest / f"{p}.parquet") for p in PARTS[s.mode]}
    need = sum(map(len, tables.values())) * 4 * a7.SHAPE[0] * a7.SHAPE[1]
    free = shutil.disk_usage(s.layout.root).free
    if free < need + float(s.cfg["resources"]["min_free_disk_gb"]) * 1e9:
        raise RuntimeError(f"{free / 1e9:.0f} GB free, but the inputs need {need / 1e9:.0f} GB and a reserve")
    record: dict[str, Any] = {"parts": {}}
    outputs = []
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(s, "eligible")) as pool:
        for part, frames in tables.items():
            record["parts"][part], files = A7.write_inputs(s, part, frames, pool)
            outputs += files
    write_receipt(s, "inputs", "prepare", outputs, record, after=["labels"])
    return record


def load_part(s: Study, name: str, tables: bool = True) -> Part:
    """Open a prepared part after checking that labels and inputs have finished and share one order.

    ``tables=False`` leaves out the site tables. Training needs only the arrays, and the training part has tens of
    millions of sites.

    .. code-block:: python

        load_part(s, "train", tables=False).labels.cache.frame(0)
    """
    if name not in PARTS[s.mode]:
        raise PermissionError(f"the mode {s.mode} has no part {name}")
    labels, inputs = (finished(s, k) for k in ("labels", "inputs"))
    frames = pd.read_parquet(s.layout.manifest / f"{name}.parquet")
    order, folder = frame_order_sha256(frames), s.layout.root / "cache" / name
    if any(r["record"]["parts"][name]["frame_order_sha256"] != order for r in (labels, inputs)):
        raise RuntimeError(f"labels and inputs of {name} have different frame orders")
    if not (frames["kind"].isin(KINDS).all() and (frames["root_key"] == ARCHIVE).all()
            and frames["role"].isin(s.roles).all()):
        raise PermissionError(f"the part {name} holds frames that this mode may not use")
    if tables:
        own = A7.part_labels(s, name, frames)
    else:
        cache = LabelCache(folder)
        if cache.record["frame_order_sha256"] != order:
            raise RuntimeError(f"the label arrays of {name} have another frame order")
        own = Labels(name, frames, pd.DataFrame(), pd.DataFrame(), cache)
    c = s.v2["inputs"]
    return Part(name, frames, own, folder, float(c["log_offset"]), float(c["log_ceiling"]))


def sites_per_frame(part: Part) -> tuple[np.ndarray, np.ndarray]:
    """Accepted and unresolved sites of every frame of a part.

    .. code-block:: python

        accepted, unresolved = sites_per_frame(load_part(s, "train", tables=False))
    """
    return tuple(np.diff(np.asarray(part.labels.cache.array(f"{k}_offsets"))) for k in ("peak", "unresolved"))


def spread(frames: pd.DataFrame, text: str, count: int, bands: Sequence[Sequence[int]]) -> np.ndarray:
    """Fixed panel of ``count`` frames per kind and angle, spread over families and thickness bands.

    .. code-block:: python

        spread(primary, "rotated-progress-v1", 64, s.r5["evaluation"]["thickness_bands_A"])
    """
    from bragg_spotiflow.round7.panels import spread_frames

    # One view per parent and kind: the training part has several.
    return spread_frames(frames[frames["view_rank"] == 0], text, count, bands)


__all__ = ["PARTS", "check_expected", "choose_views", "exclusions", "load_part", "part_frames", "prepare_inputs",
           "prepare_labels", "reconcile_primary", "sites_per_frame", "spread"]
