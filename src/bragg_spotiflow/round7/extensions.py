"""The two conditional schedule checks: when they may run, what they train on, and how they are compared.

``Mixed-wide`` changes only which zone or free view a parent shows: the frozen list of its views is cycled over the
retained depths. ``Eight-pass`` repeats the balanced four-pass cycle twice for both recipes with one cosine over eight
passes, from the paired initial states. Both read sealed results only, never retrain a main fit and never change the
primary decision. They start only through the launcher's ``extensions`` mode.

.. code-block:: python

    [r["status"] for r in resolve(s)]        # ['not eligible', 'unknown']
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.round7 import evaluate as E
from bragg_spotiflow.round7 import integrity
from bragg_spotiflow.round7.arrays import Part, label_views, part_labels, write_inputs, write_label_arrays
from bragg_spotiflow.round7.census import Blocked, write_table
from bragg_spotiflow.round7.integrity import KEY
from bragg_spotiflow.round7.panels import FRAME_COLUMNS
from bragg_spotiflow.round7.plan import MAIN, forecast, stage_fits
from bragg_spotiflow.round7.sampler import Schedule, stream_sha256
from bragg_spotiflow.round7.settings import KINDS, Settings, fit_name, main_fits, receipt, write_receipt
from bragg_spotiflow.round7.training import FitData, fit_signature, make_fit_data

WIDE, EIGHT = "Mixed-wide", "Eight-pass"
PART = "wide"                                          # cache folder and manifest of the Mixed-wide frames


# ---------------------------------------------------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------------------------------------------------


def view_lists(s: Settings) -> pd.DataFrame:
    """Eligible views per retained detector parent and kind, in their frozen order.

    .. code-block:: python

        view_lists(s).groupby(["parent_uuid", "kind"]).size().max()        # 5
    """
    views = pd.read_parquet(s.layout.manifest / "final_views.parquet")
    kept = pd.read_parquet(s.layout.manifest / "triplets.parquet")["parent_uuid"].unique()
    use = views["parent_uuid"].isin(kept) & views["panel"].isin(("train", "unused"))
    return views[use].sort_values(["parent_uuid", "kind", "view_rank"], ignore_index=True)


def wide_trigger(s: Settings) -> dict[str, Any]:
    """Mixed-wide needs an adopted Mixed result and parents with more than one valid zone or free view.

    .. code-block:: python

        wide_trigger(s)["status"]
    """
    action = read_json(s.layout.root / "decisions.json")["primary"]["recommendation"]["action"]
    lists = view_lists(s)
    n = lists[lists["kind"] != "U"].groupby(["parent_uuid", "kind"]).size()
    evidence = {"primary_action": action, "additional_views": int((lists["panel"] == "unused").sum()),
                "parents_with_a_choice": int((n > 1).groupby(level=0).any().sum()),
                "parents_with_one_choice": int((n.groupby(level=0).max() == 1).sum())}
    if action != "adopt":
        return {"status": "not eligible", "reason": f"Mixed is not adopted (primary result: {action})",
                "evidence": evidence}
    if not evidence["additional_views"]:
        return {"status": "not eligible", "reason": "no additional valid detector views exist", "evidence": evidence}
    return {"status": "eligible", "reason": "Mixed is adopted and additional valid views exist", "evidence": evidence}


def eight_trigger(s: Settings) -> dict[str, Any]:
    """Eight passes need both recipes still improving from the third to the fourth pass, in both seeds.

    Improving means a higher zone and free weak recall on the progress panel and a lower held-out total loss. A value
    that is missing or whose budget the panel does not reach leaves the trigger unknown.

    .. code-block:: python

        eight_trigger(s)["evidence"]["Mixed-s0"]
    """
    evidence, known, improving = {}, True, True
    for arm, seed in main_fits(s):
        h = pd.read_csv(s.layout.fit_dir(arm, seed) / "history.csv").set_index("pass")
        last = len(s.r7["training"]["pattern"][arm])
        rows = h.loc[[last - 1, last]]
        supported = rows[["val_weak50_Z_supported", "val_weak50_F_supported"]].astype(bool).to_numpy().all()
        recall, loss = rows["val_weak50_ZF"].to_numpy(float), rows["val_loss"].to_numpy(float)
        defined = bool(supported and np.isfinite(recall).all() and np.isfinite(loss).all())
        better = bool(defined and recall[1] > recall[0] and loss[1] < loss[0])
        evidence[fit_name(arm, seed)] = {"weak_recall": recall.tolist(), "held_out_loss": loss.tolist(),
                                         "supported": bool(supported), "improving": better if defined else None}
        known, improving = known and defined, improving and better
    if not known:
        return {"status": "unknown", "reason": "the progress panel does not support the comparison of passes 3 and 4",
                "evidence": evidence}
    if improving:
        return {"status": "eligible", "reason": "both recipes still improve in both seeds", "evidence": evidence}
    still = [k for k, v in evidence.items() if not v["improving"]]
    return {"status": "not eligible", "reason": "weak recall and held-out loss do not both improve from pass 3 to 4 in "
            f"{', '.join(still)}", "evidence": evidence}


TRIGGERS = {WIDE: wide_trigger, EIGHT: eight_trigger}


def resolve(s: Settings, left_seconds: float | None = None) -> list[dict[str, Any]]:
    """Trigger, incremental cost and run or skip decision of every extension, in the order of the configuration.

    ``left_seconds`` is the remaining GPU allowance; without it the decision only states the trigger. An extension that
    already ran keeps its status. A later one may run if an earlier one is skipped.

    .. code-block:: python

        [r["decision"] for r in resolve(s, left_seconds=14000.0)]
    """
    if receipt(s, "primary") is None:
        raise Blocked("the primary result is not sealed; no extension can be judged")
    out, left = [], left_seconds
    for name in s.r7["extensions"]:
        row = {"stage": name} | TRIGGERS[name](s)
        cost = forecast(s, name)
        row |= {"incremental_gpu_hours": cost["expected"] / 3600, "with_margin_gpu_hours": cost["with_margin"] / 3600,
                "fits": [fit_name(a, k) for a, k, _ in stage_fits(s, name)]}
        if receipt(s, f"compared-{name}") is not None:
            row["decision"], why = "done", "the comparison is complete"
        elif row["status"] != "eligible":
            row["decision"], why = "skip", row["reason"]
        elif left is None:
            row["decision"], why = "available", "supported; it starts only through the extensions mode"
        elif cost["with_margin"] > left:
            row["decision"], why = "skip", (f"needs {cost['with_margin'] / 3600:.2f} GPU-h with its margin, "
                                            f"{left / 3600:.2f} h are left")
        else:
            row["decision"], why = "run", row["reason"]
            left -= cost["with_margin"]
        out.append(row | {"decision_reason": why})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------


def wide_choice(lists: pd.DataFrame, triplets: pd.DataFrame) -> pd.DataFrame:
    """The view of every kind that each retained triplet shows: depth ``j`` of a parent shows view ``j mod n``.

    Depths count in ascending order among the retained ones of the parent. All angles of a depth share their view.

    .. code-block:: python

        wide_choice(view_lists(s), triplets)[["parent_uuid", "depth_index", "kind", "child_uuid"]]
    """
    t = triplets.sort_values(["parent_uuid", "depth_index"], ignore_index=True)
    t["place"] = t.groupby("parent_uuid").cumcount()
    v = lists.copy()
    v["choice"] = v.groupby(["parent_uuid", "kind"]).cumcount()
    v["choices"] = v.groupby(["parent_uuid", "kind"])["choice"].transform("size")
    m = t[["parent_uuid", "depth_index", "place"]].merge(v, on="parent_uuid")
    return m[m["choice"] == m["place"] % m["choices"]].drop(columns=["place", "choice"]).reset_index(drop=True)


def prepare_wide(s: Settings, workers: int) -> dict[str, Any]:
    """Labels and input windows of the Mixed-wide frames; the labels of views that were unused are computed here.

    .. code-block:: python

        prepare_wide(s, 64)["distinct_views"]
    """
    done = receipt(s, "wide", hashes=True)
    if done is not None:
        return done["record"]
    out, lists = s.layout.manifest, view_lists(s)
    triplets = pd.read_parquet(out / "triplets.parquet")
    chosen = wide_choice(lists, triplets)
    planes, allowed = (pd.read_parquet(out / f"{k}.parquet") for k in ("planes", "allowed_eligible"))
    old = pd.read_parquet(out / "train.parquet")
    fresh = lists[(lists["panel"] == "unused") & lists["child_uuid"].isin(chosen["child_uuid"])]
    labelled = label_views(s, fresh, allowed, planes, workers) if len(fresh) else []
    failed = {r["child_uuid"]: r["failures"] for r in labelled if r["failures"]}
    if failed:
        raise Blocked(f"unused views fail the label checks: {failed}")
    counts = pd.concat([old[["child_uuid", "depth_index", "alpha_mrad", "peaks", "unresolved"]],
                        pd.DataFrame([c for r in labelled for c in r["counts"]])], ignore_index=True)
    stacks = chosen[[*KEY, "depth_index", "system", "formula", "matched", "view_rank"]].merge(allowed, on=KEY)
    stacks["sim_id"] = stacks["rel_path"].str.split("/").str[1].str.removesuffix("_training.h5")
    frames = stacks.merge(planes[[*KEY, "alpha_mrad", "depth_index", "meas_digest", "pots_digest", "meas_max",
                                  "clipped"]], on=[*KEY, "alpha_mrad", "depth_index"], validate="one_to_one")
    frames = frames.merge(counts, on=["child_uuid", "depth_index", "alpha_mrad"], validate="one_to_one")
    if len(frames) != len(triplets) * len(KINDS) * 3:
        raise Blocked("the Mixed-wide part misses frames")
    families = {f: i for i, f in enumerate(sorted(old["family_id"].unique()))}
    frames["order"] = frames["kind"].map({k: i for i, k in enumerate(KINDS)})
    frames = frames.sort_values(["parent_uuid", "order", "depth_index", "alpha_mrad"], ignore_index=True)
    names = zip(frames["root_key"], frames["child_uuid"], frames["sim_id"], frames["depth_index"], strict=True)
    frames = frames.assign(frame=np.arange(len(frames)), thickness_A=20 * (frames["depth_index"] + 1),
                           family=frames["family_id"].map(families).astype(np.int64),
                           frame_id=[f"{r}/{c}/{m}/t{d:02d}" for r, c, m, d in names])
    if frames["frame_id"].duplicated().any() or not set(frames["family_id"]) <= set(families):
        raise Blocked("the Mixed-wide part repeats a frame or holds another family")
    frames = frames[[*FRAME_COLUMNS, *(c for c in old if c not in FRAME_COLUMNS and c in frames)]]
    outputs = [write_table(out / f"{PART}.parquet", frames), *write_label_arrays(s, PART, frames, min(workers, 32))]
    with ProcessPoolExecutor(min(workers, 32), initializer=integrity.start_worker, initargs=(s, "eligible")) as pool:
        record, files = write_inputs(s, PART, frames, pool)
    distinct = chosen[chosen["kind"] != "U"].groupby("kind")["child_uuid"].nunique()
    record |= {"distinct_views": distinct.to_dict(), "newly_labelled_views": len(fresh),
               "parents": int(chosen["parent_uuid"].nunique()), "parents_with_one_choice": wide_trigger(s)["evidence"][
                   "parents_with_one_choice"]}
    write_receipt(s, "wide", "extensions", [*outputs, *files], record)
    return record


def extension_data(s: Settings, stage: str) -> FitData:
    """Frames and schedule of an extension: the slots, orders and phases of the main fits.

    .. code-block:: python

        extension_data(s, "Eight-pass").schedule.positions("Mixed-8", 0, 7)
    """
    done = receipt(s, "schedule")
    triplets = pd.read_parquet(s.layout.manifest / "triplets.parquet")
    pattern = s.r7["training"]["pattern"]
    if stage == EIGHT:
        from bragg_spotiflow.round7.arrays import load_part

        part, patterns = load_part(s, "train"), {f"{k}-8": v for k, v in pattern.items()}
    else:
        if receipt(s, "wide") is None or done is None:
            raise Blocked("the Mixed-wide frames are missing or stale")
        frames, c = pd.read_parquet(s.layout.manifest / f"{PART}.parquet"), s.v2["inputs"]
        part = Part(PART, frames, part_labels(s, PART, frames), s.layout.root / "cache" / PART,
                    float(c["log_offset"]), float(c["log_ceiling"]))
        patterns = {WIDE: pattern["Mixed"]}
    schedule = Schedule(triplets, part.frames, patterns, s.r7["experiment_id"])
    passes = int(s.r7["extensions"][stage]["passes"])
    digest = json_sha256({f"{a}-{k}": [stream_sha256(schedule.positions(a, k, j)) for j in range(passes)]
                          for a in patterns for k in s.r7["extensions"][stage]["seeds"]})
    return make_fit_data(s, part, schedule, digest)


# ---------------------------------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------------------------------


def arms(s: Settings, stage: str) -> tuple[str, str]:
    """New and reference arm of an extension.

    .. code-block:: python

        arms(s, "Eight-pass")        # ('Mixed-8', 'Original-8')
    """
    e = s.r7["extensions"][stage]
    return (stage, e["reference"]) if "reference" in e else (e["arms"][1], e["arms"][0])


def pairing_problems(s: Settings, fits: Sequence[tuple[str, int]]) -> list[str]:
    """Reasons why extension fits cannot be compared: another initial state, another length or missing results.

    .. code-block:: python

        pairing_problems(s, [("Mixed-wide", 0), ("Mixed", 0)])
    """
    records: dict[int, dict[str, Any]] = {}
    for a, k in fits:
        done = receipt(s, f"fit-{fit_name(a, k)}")
        if done is None or receipt(s, f"proposals-{fit_name(a, k)}-primary") is None:
            return [f"{fit_name(a, k)} is incomplete"]
        start = read_json(s.layout.fit_dir(a, k) / "fit.json")["init"]
        records.setdefault(k, {})[a] = start["detector"], done["record"]["updates"]
    return [f"seed {k}: initial state or updates differ" for k, r in records.items() if len(set(r.values())) > 1]


def evaluate_extension(s: Settings, stage: str, workers: int) -> dict[str, Any]:
    """Score an extension on the primary panel and compare it with its reference; secondary and never decisive.

    .. code-block:: python

        evaluate_extension(s, "Mixed-wide", 60)["decision"]["recommendation"]
    """
    done = receipt(s, f"compared-{stage}", hashes=True)
    if done is not None:
        return read_json(s.layout.scores / f"extension_{stage}.json")
    if stage == MAIN:
        raise ValueError("the main comparison is not an extension")
    seeds = [int(k) for k in s.r7["extensions"][stage]["seeds"]]
    new, reference = arms(s, stage)
    problems = pairing_problems(s, [(a, k) for k in seeds for a in (new, reference)])
    if not problems:
        data = extension_data(s, stage)
        problems = [f"{fit_name(a, k)} was trained on other frames, another order or by other code"
                    for a, k, p in stage_fits(s, stage)
                    if read_json(s.layout.fit_dir(a, k) / "done.json")["signature"] != fit_signature(s, a, k, p, data)]
    if problems:
        raise RuntimeError("; ".join(problems))
    fits = [(a, k) for a, k, _ in stage_fits(s, stage)]
    E.score_all(s, fits, "primary", workers)
    targets: Mapping[str, float] = read_json(s.layout.scores / "seal.json")["recall_targets"]
    outputs = E.draw_all(s, fits, targets, workers)
    decision, table, _ = E.compare(s, new, reference, seeds)
    names = pd.read_parquet(s.layout.scores / "families.parquet")["family_id"].tolist()
    decision = E.with_family_names(decision, names)
    tables = [table]
    # Both schedules are also shown against the four-pass Original fits; that comparison is descriptive.
    for arm in dict.fromkeys(a for a, _ in fits):
        tables.append(E.compare(s, arm, E.REFERENCE, seeds)[1].assign(note="descriptive"))
    outputs.append(write_table(s.layout.scores / f"extension_{stage}.parquet", pd.concat(tables, ignore_index=True)))
    content = {"stage": stage, "decision": decision, "data": receipt(s, "wide")["record"] if stage == WIDE else None,
               "statement": "Secondary study. It cannot change the primary decision."}
    path = s.layout.scores / f"extension_{stage}.json"
    write_json(path, content)
    write_receipt(s, f"compared-{stage}", "comparison", [*outputs, path])
    return content


__all__ = ["EIGHT", "WIDE", "arms", "eight_trigger", "evaluate_extension", "extension_data", "pairing_problems",
           "prepare_wide", "resolve", "view_lists", "wide_choice", "wide_trigger"]
