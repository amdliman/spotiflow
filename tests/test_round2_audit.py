"""Round 2 reference audit: miss accounting, A7 re-run, matched controls, lattice check, rules and blind review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
from round2_helpers import tiny_settings

from bragg_spotiflow import a7 as A7
from bragg_spotiflow import metrics as MT
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round2 import evidence as EV
from bragg_spotiflow.round2 import lattice as LT
from bragg_spotiflow.round2 import scoring as SC
from bragg_spotiflow.round2.lineage import MISS_REASONS, decode_lineage, reasons_from_stages, reference_stages
from bragg_spotiflow.round2.review import CLASSES, sample_sites
from bragg_spotiflow.round2.strata import reference_outcomes
from bragg_spotiflow.train import SplitData, _assemble

RADII = {1: 2.5, 2: 5.1, 4: 10.2}


# ---------------------------------------------------------------------------------------------------------------------
# Why references are missed
# ---------------------------------------------------------------------------------------------------------------------


def test_every_miss_has_exactly_one_reason() -> None:
    ref = np.array([[10.0, 10.0], [30.0, 30.0], [50.0, 50.0], [70.0, 70.0], [90.0, 90.0], [110.0, 110.0]])
    matched = np.array([True, False, False, False, False, False])
    # References: found; another reference took its candidate; below the cutoff; moved away by refinement; suppressed;
    # and one without any raw maximum.
    cand = np.array([[10.0, 10.0], [31.0, 30.0], [50.0, 50.5], [70.0, 73.0]])
    anchors = np.array([[10.0, 10.0], [31.0, 30.0], [50.0, 50.0], [70.0, 71.5]])
    raw = np.vstack([anchors, [[90.0, 91.0]]])
    above = np.array([True, True, False, True])
    s = reference_stages(ref, matched, cand, anchors, above, raw, 2.0)
    assert reasons_from_stages(s).tolist() == ["matched", "competition", "below_threshold", "displaced_by_refinement",
                                               "suppressed_by_nms", "no_raw_maximum"]
    # Saved v2 tables hold no raw maxima: the first two stages cannot be told apart and are named so.
    s = reference_stages(ref, matched, cand, anchors, above, None, 2.0)
    assert reasons_from_stages(s)[-2:].tolist() == ["no_candidate_unresolved"] * 2


def test_lineage_keeps_v2_candidates_and_names_the_suppressor() -> None:
    logit = np.full((256, 256), -8.0, np.float32)
    logit[60, 60], logit[60, 62], logit[60, 64], logit[200, 40] = 3.0, 2.0, 1.0, 0.5
    opts = {"nms": 3.0, "sigma": 1.0, "max_offset": 2.0, "dup": 0.5}
    flow = np.zeros((3, 256, 256), np.float32)
    flow[0] = 1.0
    cand, raw = decode_lineage(logit, flow, None, geometric_mask(1.0), opts)
    plain, _ = decode_lineage(logit, flow, None, geometric_mask(1.0), opts, lineage=False)
    assert all(np.array_equal(cand[k], plain[k], equal_nan=True) for k in plain)
    top = {(int(r), int(c)): (bool(k), int(x)) for r, c, k, x in zip(
        raw["row"], raw["col"], raw["kept"], raw["suppressor"], strict=True) if logit[r, c] > -8}
    # 62 lies 2 px from the peak at 60 and is suppressed by it; 64 is 4 px away and survives.
    assert top == {(60, 60): (True, -1), (60, 62): (False, 0), (60, 64): (True, -1), (200, 40): (True, -1)}


def test_miss_reasons_sum_to_false_negatives() -> None:
    rng = np.random.default_rng(0)
    cand, refs, raw = [], [], []
    for f in range(6):
        rc = rng.uniform(5, 250, (40, 2))
        a = np.rint(rc[rng.random(40) < 0.8] + rng.normal(0, 1.2, 2))
        refined, score = a + rng.uniform(-1.5, 1.5, a.shape), np.sort(rng.normal(0, 2, len(a)))[::-1]
        cand.append(pd.DataFrame({"frame": f, "rank": np.arange(len(a)), "logit": score, "anchor_row": a[:, 0],
                                  "anchor_col": a[:, 1], "refined_row": refined[:, 0], "refined_col": refined[:, 1]}))
        refs.append(pd.DataFrame({"frame": f, "row": rc[:, 0], "col": rc[:, 1]}))
        extra = np.rint(rc[:10] + 1)
        raw.append(pd.DataFrame({"frame": f, "row": np.r_[a[:, 0], extra[:, 0]], "col": np.r_[a[:, 1], extra[:, 1]]}))
    refs, raw = pd.concat(refs, ignore_index=True), pd.concat(raw, ignore_index=True)
    ev = SC.match_events(pd.concat(cand, ignore_index=True), refs, 2.0)
    for cutoff in (-1.0, 0.5, np.inf):
        out = reference_outcomes(ev, refs, 6, cutoff, 2.0, raw)
        tp = int((ev["tp"] & (ev["logit"] >= cutoff)).sum())
        assert out["matched"].sum() == tp == (out["reason"] == "matched").sum()
        assert out["reason"].isin(MISS_REASONS).sum() == len(refs) - tp
        assert set(out["reason_v2"]) <= {"matched", "no_candidate", "below_threshold", "competition"}


# ---------------------------------------------------------------------------------------------------------------------
# A7 re-run on a small synthetic stack
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stack(cfg: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, SplitData]:
    """Two frames of one stack: spots of decreasing height on a noisy background, labelled by A7 itself."""
    root = tmp_path_factory.mktemp("stack")
    s = tiny_settings(cfg, root)
    s.v2["paths"]["data_root"] = str(root)
    rng = np.random.default_rng(4)
    r, c = np.mgrid[:256, :256]
    planes, frames, refs, ignore = [], [], [], []
    for t in range(2):
        plane = 1.0 + 0.02 * rng.normal(size=(256, 256))
        for k, (a, b) in enumerate((a, b) for a in range(30, 230, 25) for b in range(30, 230, 25)):
            if np.hypot(a - 128, b - 128) > 8:
                plane += 2.0 * 0.92**k * np.exp(-0.5 * ((r - a - t - 0.3) ** 2 + (c - b + 0.2) ** 2))
        plane = np.maximum(plane, 0).astype(np.float32)
        planes.append(plane)
        table = A7.candidates(plane)
        keep = A7.accepted_sites(table["row"].to_numpy(), table["col"].to_numpy(), table["z"].to_numpy(),
                                 A7.direct_beam_radius_px(1.0))
        fid = f"u|{t}"
        frames.append({"frame_id": fid, "uuid": "u", "sim_id": "u1", "rel_path": "u.h5", "depth_index": t,
                       "thickness_A": 20 * (t + 1), "alpha_mrad": 1, "family_id": f"F{t}", "pots_digest": str(t)})
        good, bad = table[keep].reset_index(drop=True), table[~keep]
        refs.append(good.assign(frame_id=fid, ordinal=np.arange(len(good))))
        ignore.append(pd.DataFrame({"frame_id": fid, "row": np.rint(bad["row"]), "col": np.rint(bad["col"])}))
    with h5py.File(root / "u.h5", "w") as f:
        f["dataPots"] = np.stack(planes, axis=2)
    return s, _assemble(pd.DataFrame(frames), pd.concat(refs), pd.concat(ignore), np.array(planes))


def _events(data: SplitData, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions: most references with jitter, plus random extras."""
    rng = np.random.default_rng(seed)
    refs = MT.reference_table(data.references, data.frames, 0.75, 0.10, RADII)
    sites = np.argwhere(geometric_mask(1.0))
    parts = []
    for f, g in refs.groupby("frame"):
        rc = g[["row", "col"]].to_numpy()[rng.random(len(g)) < 0.7]
        p = np.vstack([rc + rng.normal(0, 0.4, rc.shape), sites[rng.choice(len(sites), 12, replace=False)]])
        parts.append(pd.DataFrame({"frame": f, "rank": np.arange(len(p)), "logit": -np.arange(len(p)) / 10.0,
                                   "anchor_row": np.rint(p[:, 0]), "anchor_col": np.rint(p[:, 1]),
                                   "refined_row": p[:, 0], "refined_col": p[:, 1]}))
    return refs, SC.match_events(pd.concat(parts, ignore_index=True), refs, 2.0)


def test_audit_reproduces_labels_and_catches_a_swapped_frame(stack: tuple[Any, SplitData]) -> None:
    s, data = stack
    sites = EV.validation_sites(s, data.frames, data.references, 1)
    assert (sites["reason"] == "accepted").sum() == len(data.references) > 60
    assert (sites["reason"] != "accepted").sum() > 0
    swapped = data.frames.assign(depth_index=data.frames["depth_index"].to_numpy()[::-1])
    with pytest.raises(RuntimeError, match="official labels"):
        EV.validation_sites(s, swapped, data.references, 1)


def test_z_sweep_is_official_at_seven_and_monotone(stack: tuple[Any, SplitData]) -> None:
    s, data = stack
    sites = EV.validation_sites(s, data.frames, data.references, 1)
    refs, ev = _events(data)
    t = EV.z_sweep(s, data, ev, sites, RADII).set_index("z_min")
    official = t.loc[7.0]
    assert (official["tp"], official["fp"], official["n_ref"]) == (ev["tp"].sum(), (~ev["tp"]).sum(), len(refs))
    assert official["labels_gained"] == official["labels_lost"] == official["fp_to_tp"] == official["tp_to_fp"] == 0
    assert official["original_weak_recall"] == official["reranked_weak_recall"]
    assert t["n_ref"].is_monotonic_decreasing and (t["tp"] + t["fp"] == len(ev)).all()
    assert (t["tp"] + t["fn"] == t["n_ref"]).all()


def test_evidence_covers_every_event_once(stack: tuple[Any, SplitData]) -> None:
    s, data = stack
    sites = EV.validation_sites(s, data.frames, data.references, 1)
    refs, ev = _events(data)
    cutoff = float(ev["logit"].quantile(0.2))
    e = EV.collect_evidence(s, data, ev, refs, sites, cutoff, {}, 1)
    n = e["event"].value_counts()
    selected = ev[ev["logit"] >= cutoff]
    assert n["TP"] == n["matched_ref"] == selected["tp"].sum() and n["FP"] == (~selected["tp"]).sum()
    assert n["FN"] == len(refs) - n["TP"]
    # Evidence at an accepted reference repeats A7's own numbers.
    found = e[e["event"].isin(["matched_ref", "FN"])]
    source = refs.iloc[found["source"]]
    np.testing.assert_allclose(found["I_G_site"], source["I_G"], rtol=1e-5)
    assert (found["z"] >= A7.Z_MIN).all() and np.allclose(found["accepted_px"], 0, atol=1e-6)
    assert not found["lattice_checked"].any()                       # no structure given: support stays unknown
    assert (EV.diagnose(e)[e["event"] == "FP"] == "unresolved").all()


def test_controls_respect_the_exclusions_of_their_event(stack: tuple[Any, SplitData]) -> None:
    _, data = stack
    refs, ev = _events(data)
    p, r = ev[ev["frame"] == 0], refs[refs["frame"] == 0]
    rc, tp, ref = p[["refined_row", "refined_col"]].to_numpy(), p["tp"].to_numpy(), r[["row", "col"]].to_numpy()
    claimed = np.isin(r.index, p["ref"])
    args = (rc, tp, np.rint(rc), ref, ~claimed, geometric_mask(1.0), 8.0, 8.0)
    ctl = EV.matched_controls(np.random.default_rng(1), *args)
    np.testing.assert_array_equal(ctl, EV.matched_controls(np.random.default_rng(1), *args))        # reproducible
    ok = np.isfinite(ctl[:, 0])
    assert ok.mean() > 0.9
    pixel = np.rint(ctl[ok]).astype(int)
    assert geometric_mask(1.0)[pixel[:, 0], pixel[:, 1]].all()
    # The drawn pixel keeps the 3 px spacing to every anchor; jitter moves it by at most 0.71 px.
    assert EV.nearest(ctl[ok], np.rint(rc))[0].min() >= 3 - 0.71
    # A control of an extra detection is itself unmatched: no unclaimed reference within 2 px of its pixel.
    assert EV.nearest(ctl[ok & ~tp], ref[~claimed])[0].min() > 2 - 0.71
    radius = np.abs(np.hypot(*(ctl[ok] - 128).T) - np.hypot(*(rc[ok] - 128).T))
    assert radius.max() < 8 + 0.71


# ---------------------------------------------------------------------------------------------------------------------
# Independent lattice check
# ---------------------------------------------------------------------------------------------------------------------


def rocksalt(a: float = 4.2, n: int = 9) -> np.ndarray:
    """``(Z, x, y, z)`` of an MgO-type crystal of ``n**3`` cubic cells."""
    cell = np.array(list(np.ndindex(n, n, n)), dtype=np.float64)
    fcc = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    metal = (cell[:, None] + fcc).reshape(-1, 3)
    anion = metal + np.array([0.5, 0, 0])
    return np.vstack([np.column_stack([np.full(len(p), z), a * p]) for z, p in ((12, metal), (8, anion))])


def test_lattice_check_known_answer() -> None:
    a = 4.2
    atoms = rocksalt(a)
    basis = LT.primitive_lattice(atoms)
    assert abs(np.linalg.det(basis)) == pytest.approx(a**3 / 4, rel=1e-6)            # primitive cell of an fcc lattice
    flat = LT.projected_reflections(atoms, basis, 0.08)
    flat = flat[flat["gz"].abs() < 1e-9]
    h = (flat[["row", "col"]].to_numpy() - 128) * 0.02 * a                           # Miller indices h k 0
    np.testing.assert_allclose(h, np.rint(h), atol=1e-6)
    assert (np.rint(h) % 2 == 0).all()                                               # h k 0 needs even h and k
    f = LT.scattering_factor(np.array([12, 8]), np.array([2 / a]))[:, 0]
    at_200 = flat[(np.rint(h) == [2, 0]).all(axis=1)]["amplitude"].iloc[0]
    # Four formula units per cubic cell; the 200 atoms scatter in phase.
    expected = 4 * f.sum() / a**3 * np.exp(-2 * np.pi**2 * 0.08**2 * (2 / a) ** 2)
    assert at_200 == pytest.approx(expected, rel=1e-6)


def test_lattice_support_accepts_reflections_and_not_the_gaps() -> None:
    atoms = rocksalt()
    refl = LT.projected_reflections(atoms, LT.primitive_lattice(atoms), 0.08)
    flat = refl[(refl["gz"].abs() < 1e-9)].nlargest(40, "amplitude")
    rc, strength = flat[["row", "col"]].to_numpy(), 7.0 * flat["amplitude"].to_numpy()
    gain, limit = LT.strength_calibration(rc, strength, refl)
    assert gain == pytest.approx(7.0) and limit <= np.quantile(strength, 0.06)
    assert (gain * LT.strongest_within(rc, refl) >= limit).all()
    step = 2 / 4.2 / 0.02                                                            # 200 spacing in px
    assert (gain * LT.strongest_within(rc + step / 2, refl) < limit).all()
    none = LT.strength_calibration(np.empty((0, 2)), np.empty(0), refl)
    assert np.isnan(none).all()
    # Sites that neither list contains are exactly the withheld reflections.
    left = EV.lattice_only_sites(rc[:30], strength[:30], rc[30:36], refl, np.ones((256, 256), bool))
    assert EV.nearest(rc[36:][gain * flat["amplitude"].to_numpy()[36:] >= np.quantile(strength[:30], 0.05)], left)[
        0].max(initial=0) < 1e-6
    assert (EV.nearest(left, rc[:36])[0] > 2.0).all()


def test_diagnosis_rules() -> None:
    base = {"alpha_mrad": 1, "lattice_checked": True, "lattice_support": True, "rejected_px": 1.0, "rejected_z": 5.0,
            "visibility": 0.0, "weak": False}
    rows = [
        {"event": "FP"},                                                    # lattice and a rejected maximum agree
        {"event": "FP", "lattice_support": False},
        {"event": "FP", "rejected_px": 9.0},                                # support, but nothing in the potential
        {"event": "FP", "lattice_checked": False, "lattice_support": False},
        {"event": "FN", "lattice_support": False},
        {"event": "FN", "visibility": 50.0},
        {"event": "FN"},
        {"event": "FN", "lattice_checked": False, "lattice_support": False},
        {"event": "FN", "alpha_mrad": 4},                                   # the visibility test does not work here
    ]
    # Random controls set the visibility limit; found references show whether the test works at an angle.
    rng = np.random.default_rng(0)
    rows += [{"event": "control_FP", "alpha_mrad": a, "visibility": v} for a in (1, 4) for v in rng.normal(0, 1, 200)]
    rows += [{"event": "control_TP", "alpha_mrad": a, "visibility": v} for a in (1, 4) for v in rng.normal(0, 1, 200)]
    rows += [{"event": "matched_ref", "alpha_mrad": 1, "visibility": 30.0}] * 50
    rows += [{"event": "matched_ref", "alpha_mrad": 4, "visibility": 0.0}] * 50
    t = pd.DataFrame([base | r for r in rows])
    assert EV.diagnose(t).iloc[:9].tolist() == [
        "possible_reference_omission", "detector_failure", "unresolved", "unresolved", "possible_spurious_reference",
        "detector_failure", "low_observability", "unresolved", "unresolved"]
    assert (EV.diagnose(t)[t["event"] == "matched_ref"] == "").all()


# ---------------------------------------------------------------------------------------------------------------------
# Blind review
# ---------------------------------------------------------------------------------------------------------------------


def test_review_sample_is_balanced_blind_and_reproducible() -> None:
    rng = np.random.default_rng(0)
    e = pd.DataFrame({"event": rng.choice([*CLASSES, "matched_ref"], 5000), "alpha_mrad": rng.choice([1, 2, 4], 5000),
                      "row": rng.uniform(0, 255, 5000)})
    a = sample_sites(e, 60, 3)
    pd.testing.assert_frame_equal(a, sample_sites(e, 60, 3))
    assert a.groupby(["event", "alpha_mrad"]).size().eq(4).all() and set(a["event"]) == set(CLASSES)
    assert not a["event"].is_monotonic_increasing                    # shuffled: the order carries no class
    short = sample_sites(e[(e["event"] != "lattice_only")], 60, 3)
    assert len(short) == 60


def test_review_files_hide_the_answer(stack: tuple[Any, SplitData], tmp_path: Path) -> None:
    from bragg_spotiflow.round2.review import write_review

    s, data = stack
    sites = EV.validation_sites(s, data.frames, data.references, 1)
    refs, ev = _events(data)
    e = EV.collect_evidence(s, data, ev, refs, sites, -np.inf, {}, 1)
    (s.layout.audit / "M").mkdir(parents=True, exist_ok=True)
    e.assign(diagnosis=EV.diagnose(e)).to_parquet(s.layout.audit / "M" / "evidence.parquet")
    s.r2["audit"]["review_panels"] = 8
    write_review(s, data, "M", tmp_path)
    assert pd.read_csv(tmp_path / "review" / "response.csv").columns.tolist() == ["panel", "answer", "comment"]
    assert {p.name for p in (tmp_path / "review").iterdir()} == {"panels_01.png", "response.csv"}
    key = pd.read_csv(tmp_path / "review_key" / "answer_key.csv")
    assert key["panel"].tolist() == list(range(1, 9)) and key["site_class"].notna().all()
