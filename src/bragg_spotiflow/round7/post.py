"""The CPU job after the fits: scores, the sealed decision, the other views, diagnostics, routes, report, recount.

Every step leaves receipts, so a second call continues with the first missing one. The order is fixed: nothing beyond
the primary panel is opened before the primary decision is sealed, and no later step can change it.

.. code-block:: bash

    python -m bragg_spotiflow.round7 run post --workers 60
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.round7 import controls as C
from bragg_spotiflow.round7 import diagnostics as G
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7.census import write_table
from bragg_spotiflow.round7.evaluate import REFERENCE, evaluate_additional, evaluate_primary
from bragg_spotiflow.round7.plan import MAIN, complete_name
from bragg_spotiflow.round7.prepare import log_step, verify_protocol
from bragg_spotiflow.round7.settings import Settings, fit_name, main_fits, receipt, utc, write_receipt
from bragg_spotiflow.train import decode_pool

# Tables of every fit that are joined into one file each; the others stay one file per fit.
JOINED = ("outcomes", "detections", "coverage", "chance", "valleys", "flow_errors", "flow_changes", "center_errors",
          "contrast", "visibility", "proximity", "bright_counts", "bright_balance", "penalty", "lattice_fits",
          "lattice_recall", "lattice_nodes", "training_counts")
RADII = (1.0, 2.0)


def table_path(s: Settings, name: str, fit: str | None = None) -> Path:
    """File of a diagnostic table, of one fit or joined over the fits.

    .. code-block:: python

        table_path(s, "sites", "Mixed-s0").name        # 'Mixed-s0_sites.parquet'
    """
    return s.layout.diagnostics / f"{f'{fit}_' if fit else ''}{name}.parquet"


def panel(s: Settings, name: str) -> np.ndarray:
    """Frame numbers of a fixed panel of the primary part.

    .. code-block:: python

        len(panel(s, "diagnostic"))        # at most 288
    """
    return np.sort(pd.read_parquet(s.layout.manifest / f"{name}.parquet", columns=["frame"])["frame"].to_numpy())


def save_mapping(path: Path, mapping: dict[str, Any]) -> Path:
    """Keep the lattices of the panel, for the comparison with one fixed mapping.

    .. code-block:: python

        save_mapping(path, lattice_panel(v, positions, pool))
    """
    arrays = {k: np.concatenate(v) if v else np.empty((0, 2)) for k, v in mapping["nodes"].items()}
    offsets = np.r_[0, np.cumsum([len(x) for x in mapping["nodes"]["empty"]])]
    np.savez_compressed(path, **arrays, offsets=offsets, positions=mapping["positions"],
                        **{k: mapping["sites"][k].to_numpy() for k in ("site", "distance_px")})
    write_table(path.with_suffix(".parquet"), mapping["fits"])
    return path


def load_mapping(path: Path) -> dict[str, Any]:
    """The inverse of :func:`save_mapping`.

    .. code-block:: python

        load_mapping(path)["fits"]["reason"]
    """
    with np.load(path) as z:
        cut = z["offsets"][1:-1]
        return {"nodes": {k: np.split(z[k], cut) for k in ("empty", "gap")}, "positions": z["positions"],
                "sites": pd.DataFrame({k: z[k] for k in ("site", "distance_px")}),
                "fits": pd.read_parquet(path.with_suffix(".parquet"))}


def shared_diagnostics(s: Settings, workers: int) -> None:
    """Everything that is the same for all fits: ideal decoding, pair facts, control places, capacity, one lattice.

    .. code-block:: python

        shared_diagnostics(s, 60)
    """
    if receipt(s, "diagnostics-shared") is not None:
        return
    s.layout.diagnostics.mkdir(parents=True, exist_ok=True)
    t, tables = S.load_context(s, "primary"), {}
    with decode_pool(workers) as pool:
        ideal = G.ideal_table(s, t, pool)
        n = len(t.ctx.frames)
        points = {"ideal": [x for (x,) in G.by_frame([ideal[["row", "col"]].to_numpy(np.float64)],
                                                     ideal["frame"].to_numpy(), n)]}
        tables["ideal_coverage"] = G.coverage_table(t, points, RADII, pool)
        tables["pair_facts"] = G.pair_facts(s, t, ideal)
        places = C.background_locations(s, t, pool)
        tables |= {"background": places, "background_balance": C.background_balance(t, places)}
        fixed = C.lattice_panel(G.load_scored(s, REFERENCE, main_fits(s)[0][1], pool), panel(s, "diagnostic"), pool)
    tables["synthetic_single"], tables["synthetic_pairs"] = G.synthetic_centers(s)
    tables["capacity_counts"], tables["capacity"] = C.capacity_tables(s)
    tables["matching_cost"] = C.matching_cost(s.r7["diagnostics"]["matcher_sizes"])
    tables["memory"] = C.memory_estimate(s.r7["diagnostics"]["queries"])
    mapping = save_mapping(s.layout.diagnostics / "lattice_fixed.npz", fixed)
    write_receipt(s, "diagnostics-shared", "diagnostics", [
        *(write_table(table_path(s, k), v) for k, v in tables.items()), mapping, mapping.with_suffix(".parquet")])


def diagnose_fit(job: tuple[Settings, str, int, int]) -> str:
    """All diagnostic tables of one fit (a pool task with decoder processes of its own).

    .. code-block:: python

        diagnose_fit((s, "Mixed", 0, 15))
    """
    s, arm, seed, workers = job
    name = fit_name(arm, seed)
    if receipt(s, f"diagnosed-{name}") is not None:
        return name
    facts, places = (pd.read_parquet(table_path(s, k)) for k in ("pair_facts", "background"))
    fixed, positions = load_mapping(s.layout.diagnostics / "lattice_fixed.npz"), panel(s, "diagnostic")
    with decode_pool(workers) as pool:
        v = G.load_scored(s, arm, seed, pool)
        sites = G.site_outcomes(v, pool)
        bright = C.bright_detections(v, pool)
        partners = C.match_bright(bright)
        errors, changes, histogram = G.flow_tables(v, S.load_events(s, arm, seed, "primary", radius=1.0), pool)
        own = C.lattice_panel(v, positions, pool)
        t = {"sites": sites, "pairs": G.pair_outcomes(v), "bright": bright, "bright_partners": partners,
             "outcomes": G.outcome_table(v, sites), "detections": G.detection_table(v),
             "coverage": G.coverage_table(v.t, G.stage_points(v), RADII, pool),
             "chance": G.chance_table(v, positions, RADII, pool), "flow_errors": errors, "flow_changes": changes,
             "center_errors": histogram,
             "contrast": C.contrast_table(v, sites), "visibility": C.visibility_table(v, sites),
             "proximity": C.proximity_table(v, places, pool), "bright_counts": C.bright_counts(v, bright),
             "bright_balance": C.bright_balance(bright, partners),
             "penalty": C.penalty_audit(v, bright, float(s.r7["rules"]["bright_reduction"])),
             "training_counts": C.training_proposals(s, arm, seed, pool)}
    with np.load(s.layout.diagnostics / f"maps_{name}.npz") as maps:
        t["valleys"] = G.valley_table(s, v.t, facts, {k: maps[k] for k in maps.files})
    both = [C.lattice_tables(v, m, sites, label) for label, m in (("one mapping, Original seed 0", fixed),
                                                                 ("mapping of the fit itself", own))]
    t["lattice_recall"], t["lattice_nodes"] = (pd.concat(x, ignore_index=True) for x in zip(*both, strict=True))
    t["lattice_fits"] = own["fits"]
    write_receipt(s, f"diagnosed-{name}", "diagnostics", [write_table(table_path(s, k, name), v)
                                                         for k, v in t.items()], {"cutoffs": v.cutoffs})
    return name


def transitions(s: Settings, table: str, column: str, facts: pd.DataFrame, new: str, reference: str
                ) -> pd.DataFrame:
    """How the outcome of the same sites or pairs changes from the reference to the new arm, per seed and view.

    ``facts`` has one row per site or pair with ``kind`` and one boolean column per group.

    .. code-block:: python

        transitions(s, "pairs", "outcome_prefix", facts, "Mixed", "Original")
    """
    rows, groups = [], [c for c in facts if facts[c].dtype == bool]
    for seed in s.r7["training"]["seeds"]:
        a, b = (pd.read_parquet(table_path(s, table, fit_name(x, seed)), columns=[column])[column].to_numpy()
                for x in (reference, new))
        d = facts.assign(before=a, after=b)
        for g in groups:
            rows.append(d[d[g]].groupby(["kind", "before", "after"], as_index=False).size().assign(seed=seed, group=g))
    return pd.concat(rows, ignore_index=True)


def join_diagnostics(s: Settings) -> list[Path]:
    """One table per question over all main fits, and the transitions between the arms.

    .. code-block:: python

        join_diagnostics(s)
    """
    fits, out = main_fits(s), []
    for name in JOINED:
        parts = [pd.read_parquet(table_path(s, name, fit_name(a, k))).assign(arm=a, seed=k) for a, k in fits]
        out.append(write_table(table_path(s, name), pd.concat(parts, ignore_index=True)))
    t = S.load_context(s, "primary")
    refs, kind = t.ctx.refs, t.ctx.frames["kind"].to_numpy()
    sites = pd.DataFrame({"kind": kind[refs["frame"].to_numpy()], "all": True, "weak": refs["weak"].to_numpy(bool),
                          "visible_weak": refs["visible_weak"].to_numpy(bool)})
    facts = pd.read_parquet(table_path(s, "pair_facts"))
    pairs = pd.DataFrame({"kind": facts["kind"], "primary": facts["primary"].to_numpy(bool),
                          "primary_nearest": (facts["primary"] & facts["nearest_neighbors"]).to_numpy(bool)})
    new = next(a for a, _ in fits if a != REFERENCE)
    out += [write_table(table_path(s, "site_transitions"), transitions(s, "sites", "stage_prefix", sites, new,
                                                                       REFERENCE)),
            write_table(table_path(s, "pair_transitions"), transitions(s, "pairs", "outcome_prefix", pairs, new,
                                                                       REFERENCE)),
            write_table(table_path(s, "pair_summary"), pair_summary(s, facts))]
    return out


def pair_summary(s: Settings, facts: pd.DataFrame) -> pd.DataFrame:
    """Shares of the primary close pairs that are still separate at every stage, by separation, overlap and strength.

    .. code-block:: python

        pair_summary(s, facts).query("division == 'all'")
    """
    keep = facts["primary"].to_numpy(bool)
    f = facts[keep]
    cuts = {"all": np.zeros(len(f), int), "separation from (px)": f["fine_bin_px"].to_numpy(),
            "angle (mrad)": f["alpha_mrad"].to_numpy(), "weak members": f["weak_members"].to_numpy(),
            "separation / diameter": np.digitize(f["separation_over_diameter"], [0.25, 0.5, 1.0]),
            "accepted sites in frame": f["crowding"].to_numpy(),
            "nearest neighbors": f["nearest_neighbors"].to_numpy()}
    rows = []
    for arm, seed in main_fits(s):
        p = pd.read_parquet(table_path(s, "pairs", fit_name(arm, seed)))[keep]
        flags = pd.DataFrame({
            "kind": f["kind"].to_numpy(), "pairs": 1, "ideal_two_peaks": f["ideal_two_peaks"].to_numpy(bool),
            "ideal_both_accurate": f["ideal_both_accurate"].to_numpy(bool),
            **{k: p[k].to_numpy(bool) for k in ("raw", "survive", "refined", "associated")},
            **{f"recovered_{x}": (p[f"stage_{x}"] == "recovered").to_numpy() for x in G.POINTS},
            **{o: (p["outcome_prefix"] == o).to_numpy() for o in G.PAIR_OUTCOMES[1:]}})
        for division, value in cuts.items():
            rows.append(flags.assign(value=np.asarray(value).astype(str)).groupby(
                ["kind", "value"], as_index=False).sum().assign(division=division, arm=arm, seed=seed))
        fine = facts.assign(recovered=(pd.read_parquet(table_path(s, "pairs", fit_name(arm, seed)), columns=[
            "stage_prefix"])["stage_prefix"] == "recovered").to_numpy(), pairs=1)
        rows.append(fine.groupby(["kind", "fine_bin_px"], as_index=False).agg(
            pairs=("pairs", "sum"), recovered_prefix=("recovered", "sum"),
            ideal_two_peaks=("ideal_two_peaks", "sum")).rename(columns={"fine_bin_px": "value"}).assign(
                value=lambda d: d["value"].astype(str), division="all separations from (px)", arm=arm, seed=seed))
    return pd.concat(rows, ignore_index=True)


def run_diagnostics(s: Settings, workers: int) -> dict[str, Any]:
    """The complete error analysis of the four main fits; needs the sealed primary result.

    .. code-block:: python

        run_diagnostics(s, 60)
    """
    done = receipt(s, "diagnostics")
    if done is not None:
        return done["record"]
    shared_diagnostics(s, workers)
    fits = main_fits(s)
    with decode_pool(len(fits)) as pool:
        names = list(pool.map(diagnose_fit, [(s, a, k, max(1, workers // len(fits))) for a, k in fits]))
    record = {"fits": names, "panel_frames": len(panel(s, "diagnostic"))}
    write_receipt(s, "diagnostics", "diagnostics", join_diagnostics(s), record)
    return record


def run_post(s: Settings, workers: int, stages: Sequence[str] = (MAIN,)) -> dict[str, Any]:
    """Run all unfinished steps after the GPU job; extension stages only add their own comparison.

    .. code-block:: python

        run_post(load_settings(), 60)["verified"]
    """
    from bragg_spotiflow.round7.export import publish
    from bragg_spotiflow.round7.extensions import evaluate_extension
    from bragg_spotiflow.round7.recount import verify_run
    from bragg_spotiflow.round7.routing import write_branches

    verify_protocol(s)
    for stage in stages:
        if receipt(s, complete_name(stage)) is None:
            raise RuntimeError(f"the GPU work of {stage} is not complete; an incomplete comparison is not evaluated")
    steps: list[tuple[str, Callable[[], Any]]] = [
        ("primary comparison", lambda: evaluate_primary(s, workers)),
        ("additional views", lambda: evaluate_additional(s, workers)),
        ("diagnostics", lambda: run_diagnostics(s, workers))]
    steps += [(f"comparison {x}", lambda x=x: evaluate_extension(s, x, workers)) for x in stages if x != MAIN]
    steps += [("branches", lambda: write_branches(s)), ("report", lambda: publish(s, workers)),
              ("independent recount", lambda: verify_run(s, workers))]
    result: Any = None
    for name, action in steps:
        start = time.time()
        print(f"[{utc()}] {name}", flush=True)
        result = action()
        log_step(s, "post", name, round(time.time() - start, 1))
    for problem in result["problems"]:
        print(f"  problem: {problem}", flush=True)
    print(f"[{utc()}] {'verified' if result['verified'] else 'NOT verified'}: {s.package}", flush=True)
    return result


__all__ = ["JOINED", "diagnose_fit", "join_diagnostics", "load_mapping", "pair_summary", "panel", "run_diagnostics",
           "run_post", "save_mapping", "shared_diagnostics", "table_path", "transitions"]
