"""Example frames of the package: ordinary ones chosen by hash, others chosen by their outcome with a fixed rule.

All cases come from primary validation; the overlay of the three potential planes and nothing else uses detector
training. Raw planes are read through the access guard. Overlays show one seed of both methods at their real cutoffs:
the longest list with at most 50 false positives per frame in the kind of view of the frame.

.. code-block:: python

    build_examples(s, s.package)["case"]
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D

from bragg_spotiflow.a8.rule import mean_plane
from bragg_spotiflow.config import read_json
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7.census import ANGLES
from bragg_spotiflow.round7.diagnostics import calibrated_radii
from bragg_spotiflow.round7.figures import BLUES, STYLE, save
from bragg_spotiflow.round7.guard import Guard
from bragg_spotiflow.round7.integrity import stable_key
from bragg_spotiflow.round7.settings import KINDS, Settings, fit_name, receipt

FOUND, MISSED, FALSE, SPARED, UNCLEAR = "#008a17", "#dc3c3d", "#6a4ce2", "#4d4d4d", "#c98a00"
PLANES = {1: ("#257de0", "-"), 2: ("#f47230", (0, (5, 1.5))), 4: ("#00b894", (0, (1.5, 1.2)))}


class Raw:
    """Raw planes of open frames, read through the guard; the last view is kept because cases may share it.

    .. code-block:: python

        measured, potential = Raw(s).frame(row)
    """

    def __init__(self, s: Settings) -> None:
        self.guard = Guard.load(s, "eligible")
        allowed = pd.read_parquet(s.layout.manifest / "allowed_eligible.parquet")
        self.files = {(c, int(a)): (k, r) for c, a, k, r in zip(*(allowed[x] for x in (
            "child_uuid", "alpha_mrad", "root_key", "rel_path")), strict=True)}
        self.last: tuple[str, list[np.ndarray]] = ("", [])

    def potentials(self, child: str, depth: int) -> list[np.ndarray]:
        """The three ``dataPots`` planes of a view at one depth."""
        if self.last[0] != child:
            self.last = child, [self.guard.read(*self.files[child, a], ("dataPots",), "examples")["dataPots"]
                                for a in ANGLES]
        return [x[:, :, depth] for x in self.last[1]]

    def frame(self, row: Any) -> tuple[np.ndarray, np.ndarray]:
        """Measured linear plane and mean potential plane of a frame."""
        measured = self.guard.read(*self.files[row.child_uuid, int(row.alpha_mrad)], ("dataMeas",), "examples")
        return measured["dataMeas"][:, :, int(row.depth_index)], mean_plane(self.potentials(row.child_uuid, int(
            row.depth_index)))


# ---------------------------------------------------------------------------------------------------------------------
# Choice
# ---------------------------------------------------------------------------------------------------------------------


def most(count: np.ndarray, frames: pd.DataFrame, text: str) -> int | None:
    """Frame with the largest count, ties by hash; ``None`` if no frame has any.

    .. code-block:: python

        most(np.array([0, 3, 3]), frames, "r7-example-v1")
    """
    best = np.flatnonzero(count == count.max()) if len(count) and count.max() > 0 else []
    return min(best, key=lambda i: stable_key(text, frames["frame_id"].iloc[i])) if len(best) else None


def choose(s: Settings, t: Any) -> pd.DataFrame:
    """The cases with their rule, the number of frames and items that qualify, and the center of the crop.

    .. code-block:: python

        choose(s, S.load_context(s, "primary"))[["case", "frame", "eligible_items"]]
    """
    cfg, frames, refs = s.r7["examples"], t.ctx.frames.reset_index(drop=True), t.ctx.refs
    kind, frame = frames["kind"].to_numpy(), refs["frame"].to_numpy()
    rc, rows = refs[["row", "col"]].to_numpy(float), []
    alpha = frames["alpha_mrad"].to_numpy().astype(int)

    def add(case: str, basis: str, rule: str, chosen: int | None, items: int, able: int, center: Any = None) -> None:
        rows.append({"case": case, "basis": basis, "rule": rule, "frame": -1 if chosen is None else int(chosen),
                     "eligible_items": int(items), "eligible_frames": int(able),
                     "crop_row": np.nan if center is None else float(center[0]),
                     "crop_col": np.nan if center is None else float(center[1])})

    angles = (1, 4)[:int(cfg["ordinary_per_view"])]
    for k in KINDS:
        for a in angles:
            pool = np.flatnonzero((kind == k) & (alpha == a))
            if not len(pool):
                continue
            i = min(pool, key=lambda j: stable_key(cfg["text"], frames["frame_id"].iloc[j]))
            own = np.flatnonzero(frame == i)
            # The crop follows the site of median strength, so it does not depend on any prediction either.
            center = rc[own[np.argsort(refs["strength_rank"].to_numpy()[own])[len(own) // 2]]] if len(own) else None
            add(f"ordinary {k}, {a} mrad", "chosen by hash", "smallest hash of the frame ID; crop at the site of "
                "median strength", i, len(pool), len(pool), center)
    changed = np.isin(kind, ["Z", "F"])
    dense = np.where(alpha == 4, frames["accepted_sites"].to_numpy(), 0)
    i = most(dense, frames, cfg["text"])
    own = np.flatnonzero(frame == i)
    add("dense 4 mrad frame", "chosen by content", "most accepted sites at 4 mrad; crop at the site with the closest "
        "neighbor", i, dense.sum(), (dense > 0).sum(), rc[own[refs["separation_px"].to_numpy()[own].argmin()]]
        if len(own) else None)
    facts = pd.read_parquet(s.layout.diagnostics / "pair_facts.parquet")
    pairs = t.ctx.pairs.reset_index(drop=True)
    use = facts["primary"].to_numpy(bool) & changed[facts["frame"].to_numpy()]
    count = np.bincount(facts["frame"].to_numpy()[use], minlength=len(frames))
    i, center = most(count, frames, cfg["text"]), None
    if i is not None:
        own = np.flatnonzero(use & (facts["frame"].to_numpy() == i))
        p = own[facts["separation_px"].to_numpy()[own].argmin()]
        center = rc[pairs.loc[p, ["a", "b"]].to_numpy(int)].mean(axis=0)
    add("close pairs", "chosen by content", "zone or free frame with the most pairs 2.5 to 4 px apart; crop at the "
        "closest one", i, use.sum(), (count > 0).sum(), center)

    seeds = [int(k) for k in s.r7["training"]["seeds"]]
    reference, new = s.r7["training"]["arms"]
    found = {(a, k): pd.read_parquet(s.layout.diagnostics / f"{fit_name(a, k)}_sites.parquet",
                                     columns=["stage_prefix"])["stage_prefix"].to_numpy() == 0
             for a in (reference, new) for k in seeds}
    weak = refs["weak"].to_numpy(bool) & changed[frame]
    for case, wins, loses, verb in (("weak rescue", new, reference, "found by Mixed and missed by Original"),
                                    ("weak regression", reference, new, "found by Original and missed by Mixed")):
        site = weak & np.all([found[wins, k] for k in seeds], axis=0) & ~np.any([found[loses, k] for k in seeds],
                                                                                axis=0)
        count = np.bincount(frame[site], minlength=len(frames))
        i, own = most(count, frames, cfg["text"]), np.empty(0, int)
        if i is not None:
            own = np.flatnonzero(site & (frame == i))
        add(case, "chosen by outcome", f"zone or free frame with the most weak sites {verb} in both seeds; crop at the "
            "strongest of them", i, site.sum(), (count > 0).sum(), rc[own[refs["strength_rank"].to_numpy()[
                own].argmin()]] if len(own) else None)
    bright = pd.concat([pd.read_parquet(s.layout.diagnostics / f"{fit_name(a, seeds[0])}_bright.parquet",
                                        columns=["event", "frame", "outcome", "above_prefix", "I"]).assign(arm=a)
                        for a in (reference, new)], ignore_index=True)
    bright = bright[bright["above_prefix"] & bright["outcome"].isin(["false", "duplicate"])
                    & changed[bright["frame"].to_numpy()]]
    count = np.bincount(bright["frame"], minlength=len(frames))
    i, center = most(count, frames, cfg["text"]), None
    if i is not None:
        top = bright[bright["frame"] == i].sort_values(["I", "event"], ascending=[False, True]).iloc[0]
        e = S.load_events(s, top["arm"], seeds[0], "primary", columns=["row", "col"]).iloc[int(top["event"])]
        center = (e["row"], e["col"])
    add("bright false positives", "chosen by outcome", "zone or free frame with the most bright false positives of "
        f"both methods, seed {seeds[0]}; crop at the brightest", i, len(bright), (count > 0).sum(), center)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------------------------------


def shown(ax: plt.Axes, plane: np.ndarray, top: float, title: str) -> None:
    """A native plane, row 0 on top, white at zero and dark at ``top`` and above."""
    ax.imshow(plane, cmap="gray_r", vmin=0, vmax=top, interpolation="nearest", origin="upper")
    ax.set(xticks=[], yticks=[])
    ax.set_title(title, fontsize=8.5)
    ax.grid(False)


def outlines(ax: plt.Axes, rc: np.ndarray, radius: float, color: str, line: Any, width: float = 1.0) -> None:
    """Unfilled circles of a radius in pixels."""
    ax.add_collection(EllipseCollection(np.full(len(rc), 2 * radius), np.full(len(rc), 2 * radius), np.zeros(len(rc)),
                                        units="x", offsets=rc[:, ::-1], transOffset=ax.transData, facecolors="none",
                                        edgecolors=color, linewidths=width, linestyles=[line]))


def overlay(ax: plt.Axes, frame: Mapping[str, Any], arm: str, window: tuple[slice, slice] | None) -> None:
    """Outcome of one method on a frame: small marks on the whole frame, disk outlines and flow arrows in the crop.

    .. code-block:: python

        overlay(ax, frame, "Mixed", None)
    """
    e, sites, found = frame["events"][arm], frame["sites"], frame["found"][arm]
    status = e["status"].to_numpy()
    rc, anchor = (e[list(k)].to_numpy(float) for k in (("row", "col"), ("anchor_row", "anchor_col")))
    ax.contour(frame["mask"].astype(float), levels=[0.5], colors="#8a8a8a", linewidths=0.8, linestyles="--")
    if window is None:
        for points, color, marker in ((sites[found], FOUND, "."), (sites[~found], MISSED, "."),
                                      (rc[status == FP], FALSE, "x")):
            ax.scatter(points[:, 1], points[:, 0], s=5, color=color, marker=marker, linewidths=0.6)
        return
    outlines(ax, sites[found], frame["radius"], FOUND, "-")
    outlines(ax, sites[~found], frame["radius"], MISSED, "--")
    outlines(ax, frame["unresolved"], frame["radius"], UNCLEAR, ":")
    for code, color, marker in ((FP, FALSE, "x"), (IGNORED, SPARED, "+"), (TP, FOUND, ".")):
        ax.scatter(rc[status == code, 1], rc[status == code, 0], s=26 if code != TP else 14, color=color,
                   marker=marker, linewidths=1.1, zorder=4)
    # Arrows run from the integer maximum to the corrected center; at this scale a pixel is about 5 points wide.
    shift = rc - anchor
    ax.quiver(anchor[:, 1], anchor[:, 0], shift[:, 1], shift[:, 0], angles="xy", scale_units="xy", scale=1,
              color="#191919", width=0.004, headwidth=4, headlength=4.5, zorder=5)
    ax.set_xlim(window[1].start - 0.5, window[1].stop - 0.5)
    ax.set_ylim(window[0].stop - 0.5, window[0].start - 0.5)


def crop_window(center: tuple[float, float], half: int, size: int = 256) -> tuple[slice, slice]:
    """A square window of ``2 half`` pixels around a center, moved inside the frame.

    .. code-block:: python

        crop_window((3.0, 128.0), 24)        # (slice(0, 48), slice(104, 152))
    """
    first = [int(np.clip(round(c) - half, 0, size - 2 * half)) for c in center]
    return slice(first[0], first[0] + 2 * half), slice(first[1], first[1] + 2 * half)


def top_level(plane: np.ndarray, mask: np.ndarray) -> float:
    """Upper display limit: the 99.5th percentile outside beam and border."""
    return max(float(np.quantile(plane[mask], 0.995)), 1e-12)


def case_figure(path: Path, frame: Mapping[str, Any], title: str, half: int) -> None:
    """Full frame and crop: linear, fixed log, mean potential, and both methods over the log pattern.

    .. code-block:: python

        case_figure(out, frame, "Z view, 4 mrad, 240 A", 24)
    """
    window = crop_window(frame["center"], half)
    planes = [("measured, linear", frame["measured"], top_level(frame["measured"], frame["mask"])),
              ("measured, fixed log window", frame["log"], 1.0),
              ("mean potential of 1, 2, 4 mrad", frame["potential"], top_level(frame["potential"], frame["mask"]))]
    arms = list(frame["events"])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 5, figsize=(17.5, 7.9))
        for line, view in zip(axes, (None, window), strict=True):
            for ax, (name, plane, top) in zip(line, planes, strict=False):
                shown(ax, plane, top, name if view is None else f"{name}, crop")
                if view is None:
                    ax.add_patch(plt.Rectangle((window[1].start - 0.5, window[0].start - 0.5), 2 * half, 2 * half,
                                               fill=False, color=MISSED, linewidth=1))
                else:
                    ax.set_xlim(window[1].start - 0.5, window[1].stop - 0.5)
                    ax.set_ylim(window[0].stop - 0.5, window[0].start - 0.5)
            for ax, arm in zip(line[3:], arms, strict=True):
                shown(ax, frame["log"], 1.4, f"{arm}, seed {frame['seed']}, score at least {frame['cutoff'][arm]:.3f}")
                overlay(ax, frame, arm, view)
        handles = [Line2D([], [], color=FOUND, marker="o", markerfacecolor="none", linestyle="none"),
                   Line2D([], [], color=MISSED, marker="o", markerfacecolor="none", linestyle="none"),
                   Line2D([], [], color=FALSE, marker="x", linestyle="none"),
                   Line2D([], [], color=SPARED, marker="+", linestyle="none"),
                   Line2D([], [], color=UNCLEAR, linestyle=":"), Line2D([], [], color="#8a8a8a", linestyle="--"),
                   Line2D([], [], color="#191919", marker=">", markersize=4)]
        names = ["true site, found", "true site, missed (dashed outline)", "false positive", "ignored detection",
                 "unresolved reference", "beam and border mask", "integer peak to corrected center"]
        fig.legend(handles, names, loc="outside lower center", ncol=7, fontsize=8.5)
        fig.suptitle(title, fontsize=10, x=0.01, ha="left")
        save(fig, path)


def bright_pairs(s: Settings, t: Any, raw: Raw, path: Path, count: int = 6, half: int = 12) -> pd.DataFrame:
    """Bright false positives of Original beside their matched bright true detections, chosen by hash.

    .. code-block:: python

        bright_pairs(s, t, Raw(s), folder / "examples" / "bright_pairs.png")
    """
    arm, seed = s.r7["training"]["arms"][0], int(s.r7["training"]["seeds"][0])
    folder, name = s.layout.diagnostics, fit_name(arm, seed)
    bright = pd.read_parquet(folder / f"{name}_bright.parquet")
    pairs = pd.read_parquet(folder / f"{name}_bright_partners.parquet")
    pairs = pairs[(pairs["true_event"] >= 0) & pairs["kind"].isin(["Z", "F"])]
    known = bright.set_index("event")
    ev = S.load_events(s, arm, seed, "primary", columns=["frame", "anchor_row", "anchor_col"])
    frames = t.ctx.frames.reset_index(drop=True)
    order = sorted(range(len(pairs)), key=lambda i: stable_key(
        s.r7["examples"]["text"], frames["frame_id"].iloc[int(pairs["frame"].iloc[i])],
        int(pairs["false_event"].iloc[i])))
    chosen = pairs.iloc[order[:count]]
    if chosen.empty:
        return pd.DataFrame()
    rows = []
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(chosen), 6, figsize=(12.5, 2.15 * len(chosen) + 0.4), squeeze=False)
        for line, pair in zip(axes, chosen.itertuples(), strict=True):
            for start, (event, label) in zip((0, 3), ((pair.false_event, "false"), (pair.true_event, "true")),
                                             strict=True):
                e, b = ev.iloc[int(event)], known.loc[int(event)]
                row = frames.iloc[int(e["frame"])]
                measured, potential = raw.frame(row)
                mask = geometric_mask(float(row["alpha_mrad"]))
                w = crop_window((e["anchor_row"], e["anchor_col"]), half)
                log = S.opened(s, "primary")[0].window(int(e["frame"]))
                for ax, plane, top, text in zip(line[start:start + 3], (measured, log, potential), (
                        top_level(measured, mask), 1.0, top_level(potential, mask)), ("linear", "log", "potential"),
                        strict=True):
                    shown(ax, plane, top, f"{label}, {text}")
                    ax.set_xlim(w[1].start - 0.5, w[1].stop - 0.5)
                    ax.set_ylim(w[0].stop - 0.5, w[0].start - 0.5)
                    ax.plot([w[1].start + 0.5, w[1].start + 0.5 + 5], [w[0].stop - 2] * 2, color="#191919")
                line[start].set_ylabel(f"{pair.kind}, {pair.alpha_mrad} mrad\n{int(b['thickness_A'])} Å", fontsize=8)
                rows.append({"pair": len(rows) // 2, "class": label, "frame_id": row["frame_id"],
                             "anchor_row": int(e["anchor_row"]), "anchor_col": int(e["anchor_col"]),
                             "partner": pair.partner, "eligible_pairs": len(pairs),
                             **{k: b[k] for k in ("I", "C", "logit", "nearest_accepted_px", "neighbors")}})
        fig.suptitle(f"Bright false positives of {arm}, seed {seed}, and matched true detections (bar: 5 px)",
                     fontsize=10, x=0.01, ha="left")
        save(fig, path)
    return pd.DataFrame(rows)


def plane_overlay(s: Settings, raw: Raw, path: Path, half: int = 24) -> pd.DataFrame:
    """Contours of the three potential planes of one training view per kind, around its strongest far site.

    .. code-block:: python

        plane_overlay(s, Raw(s), folder / "examples" / "plane_alignment.png")
    """
    frames, rows = pd.read_parquet(s.layout.manifest / "train.parquet"), []
    depth = int(s.r7["integrity"]["near_duplicate"]["depth_indices"][0])
    depth = depth if (frames["depth_index"] == depth).any() else int(frames["depth_index"].max())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6))
        for ax, kind in zip(axes, KINDS, strict=True):
            own = frames[(frames["kind"] == kind) & (frames["depth_index"] == depth) & (frames["alpha_mrad"] == 4)]
            r = own.iloc[min(range(len(own)), key=lambda i: stable_key(s.r7["examples"]["text"], own["frame_id"].iloc[
                i]))]
            planes = raw.potentials(r["child_uuid"], depth)
            far = np.hypot(*(np.indices(planes[0].shape) - 128)) > 40
            inner = np.zeros_like(far)
            inner[half:-half, half:-half] = True
            center = np.unravel_index(np.where(far & inner, mean_plane(planes), -np.inf).argmax(), far.shape)
            w = crop_window(center, half)
            crop = mean_plane(planes)[w]
            shown(ax, np.sqrt(np.maximum(mean_plane(planes), 0)), float(np.sqrt(crop.max())) * 1.6,
                  f"{kind}, depth {20 * (depth + 1)} Å")
            grid = np.arange(256)
            for a, plane in zip(ANGLES, planes, strict=True):
                ax.contour(grid[w[1]], grid[w[0]], plane[w], levels=[0.15 * plane[w].max(), 0.5 * plane[w].max()],
                           colors=PLANES[a][0], linestyles=[PLANES[a][1]], linewidths=1.3)
            ax.set_xlim(w[1].start - 0.5, w[1].stop - 0.5)
            ax.set_ylim(w[0].stop - 0.5, w[0].start - 0.5)
            rows.append({"kind": kind, "child_uuid": r["child_uuid"], "depth_index": depth, "row": int(center[0]),
                         "col": int(center[1])})
        fig.legend([Line2D([], [], color=c, linestyle=q) for c, q in PLANES.values()],
                   [f"potential plane stored with {a} mrad" for a in PLANES], loc="outside lower center", ncol=3,
                   fontsize=8.5)
        save(fig, path)
    return pd.DataFrame(rows)


def training_snapshots(s: Settings, path: Path) -> pd.DataFrame:
    """Input and predicted heatmap after every pass for one frame per kind, first seed of both methods.

    .. code-block:: python

        training_snapshots(s, folder / "examples" / "training_snapshots.png")
    """
    panel = pd.read_parquet(s.layout.manifest / "snapshots.parquet").reset_index(drop=True)
    seed, arms = int(s.r7["training"]["seeds"][0]), s.r7["training"]["arms"]
    rows = [(k, int(np.flatnonzero((panel["kind"] == k) & (panel["alpha_mrad"] == 2))[0]), a) for k in KINDS
            for a in arms if ((panel["kind"] == k) & (panel["alpha_mrad"] == 2)).any()]
    passes = range(int(read_json(s.layout.fit_dir(arms[0], seed) / "fit.json")["passes"]) + 1)
    windows = S.opened(s, "primary")[0].windows
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), len(passes) + 1, figsize=(2.15 * len(passes) + 3, 2.15 * len(rows) + 0.6),
                                 squeeze=False)
        for n, (line, (kind, i, arm)) in enumerate(zip(axes, rows, strict=True)):
            shown(line[0], np.asarray(windows[int(panel["frame"][i])], float), 1.0, "" if n else "input, log window")
            for ax, p in zip(line[1:], passes, strict=True):
                with np.load(s.layout.fit_dir(arm, seed) / "maps" / f"pass-{p}.npz") as z:
                    logits = z["logits"][i].astype(np.float64)
                drawn = ax.imshow(1 / (1 + np.exp(-logits)), cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                ax.grid(False)
                ax.set_title("" if n else f"pass {p}" if p else "before training", fontsize=8.5)
            line[0].set_ylabel(f"{kind}, {arm}", fontsize=8.5)
        fig.colorbar(drawn, ax=axes, location="bottom", shrink=0.4, aspect=40, pad=0.01, label="predicted heatmap")
        save(fig, path)
    return panel.assign(seed=seed)


def build_examples(s: Settings, folder: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Choose and draw all examples; returns the figure list and the tables that identify every frame shown.

    .. code-block:: python

        figures, tables = build_examples(s, s.package)
    """
    t = S.load_context(s, "primary")
    part, radii = S.opened(s, "primary")[0], calibrated_radii(s)
    raw, seed = Raw(s), int(s.r7["training"]["seeds"][0])
    arms = list(s.r7["training"]["arms"])
    cutoffs = {a: receipt(s, f"diagnosed-{fit_name(a, seed)}")["record"]["cutoffs"]["prefix"] for a in arms}
    events = {a: S.load_events(s, a, seed, "primary", columns=["frame", "logit", "status", "ref", "row", "col",
                                                              "anchor_row", "anchor_col"]) for a in arms}
    cases, frames, refs = choose(s, t), t.ctx.frames.reset_index(drop=True), t.ctx.refs
    figures, lines = [], []
    for c in cases.to_dict("records"):
        line = dict(c)
        if c["frame"] >= 0:
            i, r = c["frame"], frames.iloc[c["frame"]]
            own = np.flatnonzero(refs["frame"].to_numpy() == i)
            angle, measured = int(r["alpha_mrad"]), raw.frame(r)
            unclear = t.ctx.labels.unresolved
            frame = {"measured": measured[0], "potential": measured[1], "log": np.asarray(part.windows[i], float),
                     "mask": geometric_mask(float(angle)), "sites": refs[["row", "col"]].to_numpy(float)[own],
                     "unresolved": unclear.loc[unclear["frame"] == i, ["row", "col"]].to_numpy(float), "seed": seed,
                     "radius": radii[angle], "events": {}, "found": {},
                     "center": (c["crop_row"], c["crop_col"]) if np.isfinite(c["crop_row"]) else (128, 160),
                     "cutoff": {a: cutoffs[a].get(r["kind"], np.inf) for a in arms}}
            for a in arms:
                e = events[a]
                e = e[(e["frame"] == i) & (e["logit"].to_numpy(np.float64) >= frame["cutoff"][a])]
                hit = np.zeros(len(refs), bool)
                hit[e.loc[e["status"] == TP, "ref"]] = True
                frame["events"][a], frame["found"][a] = e, hit[own]
                line |= {f"{a}_cutoff": frame["cutoff"][a], f"{a}_found": int(hit[own].sum()),
                         f"{a}_false": int((e["status"] == FP).sum()),
                         f"{a}_ignored": int((e["status"] == IGNORED).sum())}
            line |= {k: r[k] for k in ("frame_id", "kind", "alpha_mrad", "depth_index", "thickness_A", "parent_uuid",
                                       "child_uuid", "sim_id", "formula", "system")}
            line |= {"seed": seed, "sites": len(own), "disk_radius_px": frame["radius"]}
            counts = "; ".join(f"{a}: {line[f'{a}_found']} of {len(own)} sites found, {line[f'{a}_false']} false"
                               for a in arms)
            name = f"examples/{c['case'].replace(',', '').replace(' ', '_')}.png"
            case_figure(folder / name, frame, f"{c['case']} ({c['basis']}). {r['kind']} view, {angle} mrad, "
                        f"{int(r['thickness_A'])} Å, {r['formula']}. {counts}\nframe {r['frame_id']}",
                        int(s.r7["examples"]["crop_px"]))
            line["file"] = name
            figures.append({"file": name, "title": f"Example: {c['case']}", "caption":
                            f"{c['basis'].capitalize()}: {c['rule']}. {c['eligible_items']} items in "
                            f"{c['eligible_frames']} frames qualify.", "sources": "tables/examples.csv.gz"})
        lines.append(line)
    tables = {"examples": pd.DataFrame(lines)}
    for name, title, caption, draw in (
            ("bright_pairs", "Bright false positives beside matched true detections",
             "Chosen by hash among the matched pairs; same angle, thickness band and intensity class.",
             lambda p: bright_pairs(s, t, raw, p)),
            ("plane_alignment", "The three stored potential planes of the same view and depth",
             "Detector-training views chosen by hash. Contours at 15 and 50 % of the maximum in the crop.",
             lambda p: plane_overlay(s, raw, p)),
            ("training_snapshots", "Predicted heatmaps during training",
             "One fixed 2 mrad validation frame per kind of view.", lambda p: training_snapshots(s, p))):
        table = draw(folder / "examples" / f"{name}.png")
        if len(table):
            tables[name] = table
            figures.append({"file": f"examples/{name}.png", "title": title, "caption": caption,
                            "sources": f"tables/{name}.csv.gz"})
    return pd.DataFrame(figures), tables


__all__ = ["Raw", "build_examples", "case_figure", "choose", "crop_window", "most", "plane_overlay"]
