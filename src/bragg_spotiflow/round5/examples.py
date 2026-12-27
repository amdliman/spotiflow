"""Aligned visual evidence of fixed and rule-selected frames: planes, previews, sites, candidates, attention edges.

Selection is by rule only. Development cases, the historical case and twelve score-independent test frames do not
depend on any result; percentile frames and named outcomes do and are labelled so. Images keep their native rows and
columns. Detections come from the scored event tables of seed 0, and every frame's counts are checked against them.
Candidate heads change scores at fixed points, so they have no heatmap.

.. code-block:: python

    build_examples(s, verify_lock(s), out / "examples")["frames"]
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from bragg_spotiflow.config import read_json
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.frames import load_labels, read_raw
from bragg_spotiflow.round3.scoring import pair_outcomes
from bragg_spotiflow.round4 import scoring as R4
from bragg_spotiflow.round4.data import case_frames, split_tables
from bragg_spotiflow.round5 import audit, decisions
from bragg_spotiflow.round5 import heads as H
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.data import LEVELS, Assets
from bragg_spotiflow.round5.predict import load_detector
from bragg_spotiflow.round5.settings import Settings, detector_spec
from bragg_spotiflow.round5.targets import fine_target, site_widths

SEED = 0
RANKS = 400                                # candidates listed per detector: every one in the first 400 of any score
UNITS = {"measured": "raw intensity (linear)", "measured_log": "model input, log window in [0, 1]",
         "potential_1": "projected potential map 1", "potential_2": "projected potential map 2",
         "potential_3": "projected potential map 3", "potential_mean": "mean of the three potential maps",
         "valid_mask": "1 = scored geometry", "ignored_mask": "1 = excluded by the A8 labels"}


def write_png(path: Path, plane: np.ndarray, low: float = 0.0, high: float = 1.0) -> None:
    """8-bit grayscale preview of a plane between two fixed limits, without resampling, row 0 on top.

    .. code-block:: python

        write_png(out / "x.png", heat, 0.0, 1.0)
    """
    scaled = np.clip((np.asarray(plane, np.float64) - low) / (high - low if high > low else 1.0), 0.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.floor(scaled * 255.0 + 0.5).astype(np.uint8), mode="L").save(path, format="PNG", optimize=True)


def write_stack(path: Path, planes: Sequence[np.ndarray]) -> None:
    """Planes as one gzipped little-endian float32 stack ``(n, 256, 256)`` in C order.

    .. code-block:: python

        np.frombuffer(gzip.open(path).read(), "<f4").reshape(-1, 256, 256)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as fh:
        fh.write(np.stack(planes).astype("<f4").tobytes())


# ---------------------------------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------------------------------


def score_independent(s: Settings, frames: pd.DataFrame) -> pd.DataFrame:
    """Test frames in hash order, a few per angle from different families and rotating thickness bands.

    .. code-block:: python

        score_independent(s, split_tables(s, "test")).groupby("angle").size()        # 4 each
    """
    cfg = s.r5["examples"]
    order = audit.fixed_order(frames["frame_id"].tolist(), cfg["text"])
    band = R4.thickness_band(frames["thickness_A"].to_numpy(), s.r5["evaluation"]["thickness_bands_A"])
    alpha, family = frames["alpha_mrad"].to_numpy(), frames["family_id"].to_numpy()
    used: set[str] = set()
    rows = []
    for angle in s.r5["angles"]:
        seen: dict[str, int] = {}
        for _ in range(int(cfg["per_angle"])):
            left = [int(p) for p in order if alpha[p] == angle and int(p) not in [r["position"] for r in rows]]
            if not left:
                break
            # A new family first, then the least used thickness band, then the hash order.
            best = min(left, key=lambda p: (family[p] in used, seen.get(band[p], 0)))
            used.add(family[best])
            seen[band[best]] = seen.get(band[best], 0) + 1
            rows.append({"position": best, "angle": int(angle)})
    return pd.DataFrame(rows)


def frame_changes(s: Settings, t: SC.SplitTables, first: str, second: str, seeds: Sequence[int]) -> pd.DataFrame:
    """Per-frame changes ``first - second`` at the frozen validation cutoffs, averaged over the seeds.

    Columns: ``weak`` (fraction of the frame's weak sites), ``bright_fp``, ``bright_found``, ``pairs`` (primary pairs
    with both members accurate) and ``weak_n``.

    .. code-block:: python

        frame_changes(s, t, "B0.R3", "B0", [0, 1])["weak"].quantile(0.98)
    """
    n, refs = len(t.ctx.frames), t.ctx.refs
    low, high = s.r5["evaluation"]["pair_primary_px"]
    pairs = t.ctx.pairs[t.ctx.pairs["separation_px"].between(low, high, inclusive="left")]
    main = f"{s.r5['evaluation']['budget']:g}"
    total: dict[str, np.ndarray] = {}
    for sign, system in ((1.0, first), (-1.0, second)):
        for seed in seeds:
            folder = SC.result_folder(s, system, seed, t.ctx.split)
            table = pd.read_parquet(folder / "frames.parquet", columns=["found_weak_fraction", "weak_n"])
            distance = np.load(folder / "match_distance.npy")
            cut = read_json(folder / "summary.json")["frozen"][main]["cutoff"]
            ev = pd.read_parquet(folder / "events.parquet", columns=["frame", "logit", "status", "bright"],
                                 filters=[("logit", ">=", cut)])
            fp = ev[(ev["status"] == SC.SC.FP) & ev["bright"]]
            both = pair_outcomes(pairs, distance, float(s.r5["evaluation"]["match_radius_px"]))["both"].to_numpy()
            parts = {"weak": table["found_weak_fraction"].to_numpy(np.float64),
                     "bright_fp": np.bincount(fp["frame"], minlength=n),
                     "bright_found": np.bincount(refs["frame"][refs["bright"].to_numpy(bool) & np.isfinite(distance)],
                                                 minlength=n),
                     "pairs": np.bincount(refs["frame"].to_numpy()[pairs["a"].to_numpy()[both]], minlength=n)}
            for k, v in parts.items():
                total[k] = total.get(k, 0.0) + sign * v / len(seeds)
            weak_n = table["weak_n"].to_numpy()
    return pd.DataFrame(total).assign(weak_n=weak_n)


def outcome_selected(s: Settings, t: SC.SplitTables) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Percentile frames of the paired weak-recall change and one frame per named outcome, with the missing ones.

    .. code-block:: python

        chosen, missing = outcome_selected(s, t)
    """
    cfg, seeds = s.r5["examples"], [int(k) for k in s.r5["seeds"]]
    order = audit.fixed_order(t.ctx.frames["frame_id"].tolist(), cfg["text"])
    width, gate = decisions.decision(s, "width")["selected"], decisions.decision(s, "penalty")["runs"]
    rows: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []

    def add(role: str, position: int, rule: str, value: float, contrast: str) -> None:
        rows.append({"role": role, "position": int(position), "rule": rule, "value": float(value),
                     "contrast": contrast})

    named = [("C2", "B0.R3", "B0")] + ([("A", width, "B0")] if width else []) + ([("B", "B1", "B0")] if gate else [])
    tables = {q: frame_changes(s, t, a, b, seeds) for q, a, b in named}
    for question, a, b in named:
        change = tables[question]
        eligible = order[(change["weak_n"].to_numpy() >= int(cfg["min_weak"]))[order]
                         & np.isfinite(change["weak"].to_numpy())[order]]
        for q in cfg["quantiles"]:
            if len(eligible):
                values = change["weak"].to_numpy()[eligible]
                target = float(np.quantile(values, q))
                k = int(np.argmin(np.abs(values - target)))           # the first in hash order among ties
                add(f"weak-change-q{round(100 * q):02d}", eligible[k], f"nearest to the {100 * q:g}th percentile of "
                    f"the seed-mean weak recall change among {len(eligible)} frames with at least {cfg['min_weak']} "
                    "weak sites", values[k], f"{a} vs {b}")
    bright = "B" if gate else "C2"
    outcomes = [("bright-fp-removed", bright, "bright_fp", -1), ("bright-fp-introduced", bright, "bright_fp", 1),
                ("bright-site-lost", bright, "bright_found", -1), ("pair-recovered", "A", "pairs", 1),
                ("pair-merged", "A", "pairs", -1)]
    pair_of = {q: f"{a} vs {b}" for q, a, b in named}
    for role, question, column, sign in outcomes:
        if question not in tables:
            missing.append({"role": role, "reason": f"question {question} was not tested"})
            continue
        value = tables[question][column].to_numpy()[order] * sign
        if value.max() <= 0:
            missing.append({"role": role, "reason": f"no test frame shows it in {pair_of[question]}"})
            continue
        k = int(np.argmax(value))
        add(role, order[k], f"largest seed-mean {'rise' if sign > 0 else 'drop'} of {column}", value[k] * sign,
            pair_of[question])
    attention = frame_changes(s, t, "B0.R3", "B0.R1", seeds)
    eligible = order[(attention["weak_n"].to_numpy() >= int(cfg["min_weak"]))[order]]
    for role, sign in (("attention-success", 1), ("attention-failure", -1)):
        value = np.nan_to_num(attention["weak"].to_numpy()[eligible]) * sign
        if not len(value) or value.max() <= 0:
            missing.append({"role": role, "reason": "no eligible test frame shows it in B0.R3 vs B0.R1"})
        else:
            k = int(np.argmax(value))
            add(role, eligible[k], f"largest seed-mean {'gain' if sign > 0 else 'loss'} of weak recall",
                value[k] * sign, "B0.R3 vs B0.R1")
    count = np.bincount(t.ctx.labels.unresolved["frame"], minlength=len(order))
    if count.max() > 0:
        k = int(order[np.argmax(count[order])])
        add("unresolved-sites", k, "most unresolved sites", count[k], "none (a label property)")
    else:
        missing.append({"role": "unresolved-sites", "reason": "no unresolved site in the test split"})
    return pd.DataFrame(rows), missing


def select(s: Settings, t: SC.SplitTables) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Every example frame with its role, rule and identity; one row per frame and role.

    .. code-block:: python

        select(s, SC.split_context(s, "test"))[0]["role"].value_counts()
    """
    cfg = s.r5["examples"]
    frames = {k: split_tables(s, k) for k in ("train", "validation", "test")}
    development = case_frames(s, cfg["development"], frames)
    parts = [development.assign(role="development", rule="fixed development case", outcome_selected=False)]
    chosen = score_independent(s, frames["test"])
    parts.append(chosen.assign(role="score-independent", split="test", outcome_selected=False,
                               rule="hash order; new family first, then the least used thickness band"))
    historical = case_frames(s, {"test": [cfg["historical_case"]]}, frames)
    parts.append(historical.assign(role="historical", rule="named case of the earlier reports",
                                   outcome_selected=False))
    selected, missing = outcome_selected(s, t)
    parts.append(selected.assign(split="test", outcome_selected=True))
    out = pd.concat(parts, ignore_index=True)
    # The historical case must be the frame of the earlier package.
    index = s.layout.project / "reports" / "sf-bragg-round3" / "examples" / "index.csv"
    known = set(pd.read_csv(index, dtype={"case_id": str})["frame_id"]) if index.is_file() else set()
    for i, r in out.iterrows():
        meta = frames[r["split"]].iloc[int(r["position"])]
        out.loc[i, "key"] = f"{r['split']}-{meta['uuid'][:8]}-d{int(meta['depth_index']):02d}-{meta['alpha_mrad']}mrad"
        for name in ("frame_id", "uuid", "depth_index", "thickness_A", "alpha_mrad", "family_id", "mat_id",
                     "pretty_formula", "system"):
            out.loc[i, name] = meta[name]
        out.loc[i, "in_round3_package"] = meta["frame_id"] in known
    return out.drop(columns=["angle"]), missing


# ---------------------------------------------------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def dense_maps(s: Settings, detectors: Sequence[str], windows: np.ndarray, alphas: np.ndarray
               ) -> dict[str, np.ndarray]:
    """Finest logits of each detector (seed 0, last epoch) on some input windows, computed on the CPU.

    .. code-block:: python

        dense_maps(s, ["B0", "A2"], windows, alphas)["B0"].shape
    """
    out = {}
    epoch = int(s.r5["schedule"]["epochs"])
    torch.set_num_threads(max(1, int(s.r5["resources"]["cpu_cpus"]) // 2))         # the job pins one thread per process
    x, angle = torch.from_numpy(windows)[:, None], torch.as_tensor(alphas, dtype=torch.float32)
    for name in detectors:
        model = load_detector(s, name, SEED, epoch, "cpu")
        parts = [model(x[a:a + 8], angle[a:a + 8], None, supervised=LEVELS)[0]["heatmaps"][0][:, 0].numpy()
                 for a in range(0, len(windows), 8)]
        out[name] = np.concatenate(parts)
    return out


def candidate_tables(s: Settings, t: SC.SplitTables, keys: Mapping[int, str], systems: Sequence[str]
                     ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Candidates (one row each), scores per system and matched sites of the example frames of a split.

    A candidate keeps its ID in every head of its detector. Listed are all candidates among the first ranks of any of
    these scores, and every detection above a cutoff. Counts above the cutoff are compared with the frame tables.

    .. code-block:: python

        candidates, scores, found = candidate_tables(s, t, {12: "test-…"}, ["B0", "B0.R3"])
    """
    main, split = f"{s.r5['evaluation']['budget']:g}", t.ctx.split
    names = np.array(["FP", "TP", "ignored"], object)
    positions = sorted(keys)
    first = np.searchsorted(t.ctx.refs["frame"].to_numpy(), np.arange(len(t.ctx.frames)))
    candidates, scores, found = [], [], []
    for proposals in dict.fromkeys(SC.proposals_path(s, n, SEED, split) for n in systems):
        own = [n for n in systems if SC.proposals_path(s, n, SEED, split) == proposals]
        base = pd.read_parquet(proposals, filters=[("frame", "in", positions)])
        keep = pd.Series(False, index=pd.MultiIndex.from_frame(base[["frame", "site"]]))
        rows = []
        for name in own:
            folder = SC.result_folder(s, name, SEED, split)
            ev = pd.read_parquet(folder / "events.parquet", filters=[("frame", "in", positions)])
            cut = read_json(folder / "summary.json")["frozen"][main]["cutoff"]
            shown = ev["logit"].to_numpy(np.float64) >= cut
            table = pd.read_parquet(folder / "frames.parquet")
            for p in positions:
                here = (ev["frame"] == p).to_numpy() & shown
                counts = [int((here & (ev["status"] == k).to_numpy()).sum()) for k in (SC.SC.TP, SC.SC.FP,
                                                                                      SC.SC.IGNORED)]
                if counts != [int(table[c].iloc[p]) for c in ("tp", "fp", "ignored")]:
                    raise AssertionError(f"{keys[p]} {name}: overlay counts {counts} differ from the frame table")
            local = np.where(ev["ref"] >= 0, ev["ref"] - first[ev["frame"]], -1)
            row = pd.DataFrame({"frame": ev["frame"], "site": ev["site"], "system": name, "score": ev["logit"],
                                "rank": ev["rank"], "outcome": names[ev["status"]], "site_id": local,
                                "distance_px": ev["dist"], "duplicate": ev["duplicate"],
                                "near_duplicate": ev["near_duplicate"], "shown": shown, "cutoff": cut})
            wanted = row[(row["rank"] < RANKS) | row["shown"]]
            keep.loc[pd.MultiIndex.from_frame(wanted[["frame", "site"]])] = True
            rows.append(row)
            matched = row[row["shown"] & (row["outcome"] == "TP")]
            found.append(matched[["frame", "site_id", "system", "distance_px", "score"]])
        listed = pd.MultiIndex.from_frame(base[["frame", "site"]])
        chosen = base[keep.loc[listed].to_numpy()]
        flags = _flags(s, t, chosen)
        candidates.append(pd.DataFrame({
            "detector": own[0] if SC.parse(own[0])[1] == "tta" else SC.parse(own[0])[0],
            "frame": chosen["frame"], "site": chosen["site"], "anchor_row": chosen["anchor_row"],
            "anchor_col": chosen["anchor_col"], "row": chosen["row"], "col": chosen["col"],
            "flow_row": chosen["row"] - chosen["anchor_row"], "flow_col": chosen["col"] - chosen["anchor_col"],
            "I": chosen["I"], "C": chosen["C"], "lattice_px": chosen["lattice_px"], **flags}))
        index = pd.MultiIndex.from_frame(chosen[["frame", "site"]])
        scores += [r[pd.MultiIndex.from_frame(r[["frame", "site"]]).isin(index)] for r in rows]

    def labelled(parts: list[pd.DataFrame]) -> pd.DataFrame:
        whole = pd.concat(parts, ignore_index=True)
        whole.insert(0, "key", whole.pop("frame").map(keys))
        return whole

    return labelled(candidates), labelled(scores), labelled(found)


def _flags(s: Settings, t: SC.SplitTables, table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Measured classes of candidates, and whether their anchor would be open to the extra penalty by the A8 lists."""
    from bragg_spotiflow.round5.measure import Kernels, classes

    kernels = Kernels.load(s.layout.measure / "kernels.npz")
    kinds = classes(kernels, t.alphas[table["frame"].to_numpy()], {k: table[k].to_numpy() for k in SC.MEASURES})
    n = len(t.ctx.frames)
    frame, margin = table["frame"].to_numpy(), audit.accepted_margin(float(s.r5["penalty"]["target_max"]))
    anchor, refined = (table[c].to_numpy(np.float64) for c in (["anchor_row", "anchor_col"], ["row", "col"]))
    near = [np.minimum(SC.nearest_site(frame, anchor, sites, n), SC.nearest_site(frame, refined, sites, n))
            for sites in (t.ctx.refs, t.ctx.labels.unresolved)]
    clear = kinds["valid_I"] & kinds["valid_C"] & (near[0] > margin)
    clear &= near[1] > float(s.r5["penalty"]["unresolved_px"])
    return {k: kinds[k] for k in ("valid_I", "valid_C", "bright", "brightest", "bright_C", "visible")} | {
        "penalty_clear_of_labels": clear}


def site_table(t: SC.SplitTables, keys: Mapping[int, str]) -> pd.DataFrame:
    """Accepted and unresolved A8 sites of the example frames with strength, status, I, C and class membership.

    .. code-block:: python

        site_table(t, keys).groupby(["key", "status"]).size()
    """
    refs = t.ctx.refs[t.ctx.refs["frame"].isin(keys)]
    columns = {"row": "row", "col": "col", "I_G": "strength", "percentile": "strength_percentile", "z": "z",
               "weak": "weak", "strong_quarter": "strong_quarter", "measured_I": "I", "measured_C": "C",
               "bright": "bright", "visible": "visible", "separation_px": "nearest_site_px"}
    first = np.searchsorted(t.ctx.refs["frame"].to_numpy(), refs["frame"].to_numpy())
    accepted = refs[list(columns)].rename(columns=columns)
    accepted.insert(0, "status", "accepted")
    accepted.insert(0, "site_id", refs.index.to_numpy() - first)
    accepted.insert(0, "key", refs["frame"].map(keys))
    other = t.ctx.labels.unresolved
    other = other[other["frame"].isin(keys)]
    unresolved = pd.DataFrame({"key": other["frame"].map(keys), "site_id": -1, "status": "unresolved",
                               "row": other["row"], "col": other["col"]})
    return pd.concat([accepted, unresolved], ignore_index=True)


@torch.no_grad()
def attention_edges(s: Settings, split: str, alphas: np.ndarray, keys: Mapping[int, str]) -> pd.DataFrame:
    """Every attention edge of the queries whose R3 score moved most in the example frames.

    The queries are the candidates with the largest increases and the largest decreases. The scores recomputed here must
    equal the saved ones.

    .. code-block:: python

        attention_edges(s, "test", alphas, keys).query("weight > 0.05")
    """
    path = SC.proposals_path(s, "B0", SEED, split)
    table = pd.read_parquet(path)
    use = np.flatnonzero(table["frame"].isin(keys))
    part = table.iloc[use]
    order = {p: i for i, p in enumerate(sorted(keys))}
    tokens = H.Tokens.build(part.assign(frame=part["frame"].map(order)),
                            np.load(path.with_suffix(".features.npy"), mmap_mode="r")[use],
                            alphas[sorted(keys)], float(s.v2["inputs"]["log_offset"]))
    saved = {k: np.load(SC.scores_path(s, f"B0.{k}", SEED, split), mmap_mode="r")[use] for k in ("R1", "R3")}
    head, stats = H.load_head(s, "B0.R3", SEED)
    half = int(s.r5["examples"]["queries_per_frame"]) // 2
    rows = []
    for p, f in order.items():
        a, b = int(tokens.offsets[f]), int(tokens.offsets[f + 1])
        if b <= a:
            continue
        kept: dict[str, Any] = {}
        batch = H.make_batch(s, tokens, stats, [f], "R3", "cpu")
        score = head(batch, keep=kept).numpy()
        if np.abs(score - saved["R3"][a:b]).max() > 1e-2:
            raise AssertionError(f"{keys[p]}: recomputed R3 scores differ from the saved ones")
        change = saved["R3"][a:b] - tokens.logit[a:b]
        ranked = np.argsort(-change, kind="stable")
        site = part["site"].to_numpy()[a:b]
        point = tokens.position[a:b].astype(np.float64)
        for q in dict.fromkeys([*ranked[:half].tolist(), *ranked[::-1][:half].tolist()]):
            index, mask = batch.index[q].numpy(), batch.mask[q].numpy()
            for layer, weight in enumerate(kept["weights"]):
                for h in range(weight.shape[2]):
                    w = weight[q, :, h].numpy()
                    rows.append(pd.DataFrame({
                        "key": keys[p], "query": site[q], "neighbor": site[index[mask]], "layer": layer, "head": h,
                        "weight": w[mask], "d_row": point[index[mask], 0] - point[q, 0],
                        "d_col": point[index[mask], 1] - point[q, 1],
                        "partner": np.where(np.flatnonzero(mask) == 0, "self",
                                            np.where(np.flatnonzero(mask) <= int(s.r5["heads"]["nearest"]), "nearest",
                                                     "highest score")),
                        "score_R0": tokens.logit[a + q], "score_R1": saved["R1"][a + q],
                        "score_R3": saved["R3"][a + q], "score_change": change[q]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def progress(s: Settings, folder: Path) -> pd.DataFrame:
    """Heatmaps of the validation development frames at the capture epochs: previews and one stack per detector.

    .. code-block:: python

        progress(s, out / "progress")[["detector", "epoch", "name", "png"]]
    """
    wanted = tuple(s.r5["examples"]["development"]["validation"])
    rows = []
    for path in sorted(s.layout.fits.glob(f"*-s{SEED}/captures/e*.npz")):
        detector, epoch = path.parents[1].name.rsplit("-s", 1)[0], int(path.stem[1:])
        with np.load(path) as z:
            names, logits = z["names"].tolist(), z["logits"].astype(np.float32)
        chosen = [k for k, n in enumerate(names) if n.startswith(wanted)]
        stack = f"{detector}_e{epoch:03d}.f32.gz"
        write_stack(folder / stack, [logits[k] for k in chosen])
        for i, k in enumerate(chosen):
            png = f"{detector}_e{epoch:03d}_{names[k]}.png"
            write_png(folder / png, 1.0 / (1.0 + np.exp(-logits[k].astype(np.float64))))
            rows.append({"detector": detector, "seed": SEED, "epoch": epoch, "name": names[k], "stack": stack,
                         "plane": i, "png": png, "quantity": "finest logits (float16 precision); preview: sigmoid, 0-1",
                         "scratch_capture": str(path)})
    return pd.DataFrame(rows)


def build_examples(s: Settings, lock: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """Write the whole example set; returns counts and the outcomes without an example.

    Files: ``index.csv`` (frames and roles), ``planes.csv`` (planes and previews), ``planes/<key>.f32.gz``,
    ``previews/*.png``, ``sites.csv.gz``, ``candidates.csv.gz``, ``scores.csv.gz``, ``matches.csv.gz``,
    ``attention.csv.gz``, ``progress/``, ``missing.csv``.

    .. code-block:: python

        build_examples(s, lock, out / "examples")["missing"]
    """
    folder.mkdir(parents=True, exist_ok=True)
    assets = Assets(s)
    contexts = {k: SC.split_context(s, k) for k in ("validation", "test")}
    chosen, missing = select(s, contexts["test"])
    chosen.to_csv(folder / "index.csv", index=False)
    pd.DataFrame(missing, columns=["role", "reason"]).to_csv(folder / "missing.csv", index=False)
    locked = {split: list(dict.fromkeys(n for n, k in listed if k == SEED)) for split, listed in (
        ("validation", decisions.systems(s, "validation")), ("test", [tuple(x) for x in lock["content"]["systems"]]))}
    detectors = list(dict.fromkeys(SC.parse(n)[0] for n in locked["test"]))
    planes, tables = [], {k: [] for k in ("sites", "candidates", "scores", "matches", "attention")}
    for split in ("train", "validation", "test"):
        part = chosen[chosen["split"] == split]
        keys = dict(sorted({int(p): k for p, k in zip(part["position"], part["key"], strict=True)}.items()))
        positions = list(keys)
        planes += _planes(s, assets, split, keys, detectors, folder)
        if split == "train":
            continue
        t = contexts[split]
        tables["sites"].append(site_table(t, keys))
        for name, table in zip(("candidates", "scores", "matches"), candidate_tables(s, t, keys, locked[split]),
                               strict=True):
            tables[name].append(table)
        tables["attention"].append(attention_edges(s, split, t.alphas, {p: keys[p] for p in positions}))
    pd.DataFrame(planes).to_csv(folder / "planes.csv", index=False)
    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(folder / f"{name}.csv.gz", index=False, float_format="%.6g",
                                                   compression={"method": "gzip", "mtime": 0})
    progress(s, folder / "progress").to_csv(folder / "progress.csv", index=False)
    roles = {k: int(v) for k, v in chosen["role"].value_counts().items()}
    return {"frames": int(chosen["key"].nunique()), "roles": roles, "missing": missing, "detectors": detectors,
            "seed": SEED, "systems": locked, "candidate_ranks_listed": RANKS}


def _planes(s: Settings, assets: Assets, split: str, keys: Mapping[int, str], detectors: Sequence[str], folder: Path
            ) -> list[dict[str, Any]]:
    """Stack and previews of every example frame of a split, and the check of the maps against the saved scores."""
    frames = split_tables(s, split)
    positions = list(keys)
    inp = s.v2["inputs"]
    windows = np.array(assets.inputs(split)[positions], np.float32)
    alphas = frames["alpha_mrad"].to_numpy(np.float64)[positions]
    maps = dense_maps(s, detectors, windows, alphas)
    labels = load_labels(s, split, frames)
    if split != "train":
        for name in detectors:
            path = SC.proposals_path(s, name, SEED, split)
            table = pd.read_parquet(path, filters=[("frame", "in", positions)],
                                    columns=["frame", "anchor_row", "anchor_col", "score"])
            i = np.searchsorted(positions, table["frame"])
            found = maps[name][i, table["anchor_row"], table["anchor_col"]]
            if np.abs(found - table["score"].to_numpy()).max(initial=0) > 0.05:
                raise AssertionError(f"{split} {name}: the recomputed heatmaps differ from the saved candidate scores")
    out = []
    for i, p in enumerate(positions):
        row, key = frames.iloc[p], keys[p]
        triplet = frames[(frames["uuid"] == row["uuid"]) & (frames["depth_index"] == row["depth_index"])]
        raw = read_raw(s, triplet, ("dataMeas", "dataPots"))
        # The three views of a slice carry one potential map each; the A8 labels use all three.
        own = int(np.flatnonzero(triplet["frame_id"].to_numpy() == row["frame_id"])[0])
        points, _, pixels = labels.cache.frame(p)
        ignored = np.zeros(raw["dataMeas"][own].shape, np.float32)
        ignored[pixels[:, 0], pixels[:, 1]] = 1.0
        content = {"measured": raw["dataMeas"][own],
                   "measured_log": log_window(raw["dataMeas"][own], inp["log_offset"], inp["log_ceiling"]),
                   **{f"potential_{k + 1}": m for k, m in enumerate(raw["dataPots"])},
                   "potential_mean": raw["dataPots"].mean(axis=0, dtype=np.float32),
                   "valid_mask": geometric_mask(float(row["alpha_mrad"])).astype(np.float32),
                   "ignored_mask": ignored}
        targets = {}
        for name in detectors:
            spec = detector_spec(s, name)
            targets.setdefault(f"target_width_{spec['width']}", (spec, []))[1].append(name)
        for name, (spec, users) in targets.items():
            content[name] = fine_target(points, site_widths(points, spec))
            UNITS[name] = f"finest target of {', '.join(users)}"
        for name in detectors:
            content[f"logits_{name}"] = maps[name][i].astype(np.float16).astype(np.float32)
            UNITS[f"logits_{name}"] = f"finest logits of {name}, seed {SEED}, last epoch (float16 precision)"
        stack = f"planes/{key}.f32.gz"
        write_stack(folder / stack, list(content.values()))
        top = float(np.percentile(content["potential_mean"], 99.5))
        previews = {"measured_log": (content["measured_log"], 0.0, 1.0),
                    "potential_mean": (content["potential_mean"], 0.0, top)}
        previews |= {n: (content[n], 0.0, 1.0) for n in targets}
        previews |= {f"logits_{n}": (1.0 / (1.0 + np.exp(-maps[n][i].astype(np.float64))), 0.0, 1.0) for n in detectors}
        for k, (name, plane) in enumerate(content.items()):
            entry = {"key": key, "plane": name, "stack": stack, "index": k, "quantity": UNITS[name],
                     "rows": plane.shape[0], "cols": plane.shape[1], "png": None}
            if name in previews:
                image, low, high = previews[name]
                entry |= {"png": f"previews/{key}_{name}.png", "display_low": low, "display_high": high,
                          "display": "sigmoid of the logits" if name.startswith("logits_") else "linear"}
                write_png(folder / entry["png"], image, low, high)
            out.append(entry)
    return out


__all__ = ["build_examples", "select"]
