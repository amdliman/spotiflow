"""All A8 stages on six specimens with a surrogate review (training and validation frames only), then its outputs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from a8_helpers import small_config
from torch.utils.data import DataLoader

from bragg_spotiflow import a7
from bragg_spotiflow.a8.__main__ import run
from bragg_spotiflow.a8.cohort import label_cohort, load_triplets, read_potential
from bragg_spotiflow.a8.rule import ANGLES, PEAK, eligible_sites, frame_masks, label_mean, mean_plane
from bragg_spotiflow.a8.settings import Settings, load_settings
from bragg_spotiflow.a8.training_cache import LabelCache, unpack_mask
from bragg_spotiflow.a8.verify import verify_package
from bragg_spotiflow.config import read_json, sha256_file
from bragg_spotiflow.targets import build_targets, valid_masks

pytestmark = [pytest.mark.data, pytest.mark.slow]
# Its first 20 A hold no atoms: the three potential planes are zero, without A7 rows and without A8 candidates.
EMPTY = {"uuid": "6705f9af-d004-4fd2-843a-880541611384", "thickness_A": 20, "alpha_mrad": 1, "category": "no_atoms"}


@pytest.fixture(scope="module")
def done(data_root: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, dict[str, Any]]:
    """One complete run."""
    s = load_settings(small_config(tmp_path_factory.mktemp("a8"), followup=[EMPTY]))
    s.root.mkdir(parents=True)
    return s, run(s, 8)


def test_run_completes_and_marks_the_package(done: tuple[Settings, dict[str, Any]]) -> None:
    s, out = done
    assert out["status"] == "complete" and out["failed_checks"] == []
    complete = read_json(s.package / "COMPLETE.json")
    assert complete["manifest_sha256"] == sha256_file(s.package / "manifest.json")
    cases = pd.read_csv(s.package / "cases.csv", dtype={"case_id": str})
    assert cases["case_id"].tolist()[:6] == ["01", "02", "03", "04", "05", "06"]
    assert set(cases["split"]) <= {"train", "validation"}
    transitions = pd.read_csv(s.package / "summaries" / "e1_transitions.csv").set_index("case_id")
    fates = transitions[["FP_to_TP", "FP_to_ignored", "FP_to_FP"]].sum(axis=1)
    assert (fates == transitions["old_FP"]).all()
    assert not (s.root / "package.tmp").exists() and (s.root / "commit_paths.txt").is_file()
    for path in s.package.rglob("*"):
        assert path.suffix in ("", ".csv", ".json", ".md") and not path.is_symlink()


def test_a_plane_without_atoms_is_an_empty_frame(done: tuple[Settings, dict[str, Any]]) -> None:
    s, _ = done
    frames = pd.read_parquet(s.root / "tables" / "frames.parquet")
    empty = frames[(frames["uuid"] == EMPTY["uuid"]) & (frames["depth_index"] == 0)]
    assert len(empty) == 3 and (empty[["candidates", "a7", "peaks", "unresolved", "ignored_px"]] == 0).all().all()
    assert pd.read_csv(s.root / "tables" / "rejected.csv").empty
    cases = pd.read_csv(s.package / "cases.csv").set_index("category")
    assert cases.loc["no_atoms", ["uuid", "depth_index", "a7", "peaks"]].tolist() == [EMPTY["uuid"], 0, 0, 0]
    cache = LabelCache(s.root / "training_cache" / "train")
    index = int(np.flatnonzero(cache.array("has_labels") & (np.diff(cache.array("peak_offsets")) == 0))[0])
    points, _, ignored = cache.frame(index)
    assert points.shape == (0, 2) and not len(ignored) and cache.batch([index])["n_points"].tolist() == [0]


def test_finished_specimens_are_reused_and_damaged_ones_redone(done: tuple[Settings, dict[str, Any]]) -> None:
    s, _ = done
    first = read_json(s.root / "labels.json")
    again = label_cohort(s, 1)
    assert again["profile"]["specimens_computed"] == 0 and again["content_sha256"] == first["content_sha256"]
    victim = sorted((s.root / "sites").glob("*.parquet"))[0]
    victim.unlink()
    redone = label_cohort(s, 1)
    assert redone["profile"]["specimens_computed"] == 1 and redone["content_sha256"] == first["content_sha256"]


def test_training_cache_equals_fresh_labels_and_feeds_torch(done: tuple[Settings, dict[str, Any]]) -> None:
    s, _ = done
    frames, triplets, _ = load_triplets(s)
    cache = LabelCache(s.root / "training_cache" / "train")
    mine = frames[frames["split"] == "train"].reset_index(drop=True)
    assert len(cache) == len(mine) and cache.array("has_labels").all()
    rng = np.random.default_rng(0)
    data = Path(s.v2["paths"]["data_root"])
    by_key = triplets.set_index(["uuid", "depth_index"])
    for i in rng.choice(len(mine), 6, replace=False):
        row = mine.iloc[i]
        triplet = by_key.loc[(row["uuid"], row["depth_index"])]
        planes = [read_potential(data / triplet[f"rel_path_{a}"], np.array([row["depth_index"]]))["pots"][:, :, 0]
                  for a in ANGLES]
        sites = label_mean(mean_plane(planes), s.a8["rule"])
        peaks = sites[eligible_sites(sites["row"], sites["col"], row["alpha_mrad"]) & (sites["label"] == PEAK)]
        points, strength, ignored = cache.frame(int(i))
        assert np.array_equal(points, peaks[["row", "col"]].to_numpy(np.float32))
        assert np.array_equal(strength, peaks["I_G"].to_numpy(np.float32))
        expected = frame_masks(sites, row["alpha_mrad"], 2.0)[0]
        assert np.array_equal(ignored, np.argwhere(expected))
        # The packed batch reproduces the supervision mask of the existing target builder before its center anchors.
        batch = cache.batch([int(i)])
        supervised = (unpack_mask(batch["geometry_bits"]) & ~unpack_mask(batch["ignore_bits"]))[0].numpy()
        assert np.array_equal(supervised, valid_masks(row["alpha_mrad"], ignored, np.empty((0, 2)), 1)[0])
        targets = build_targets(points, row["alpha_mrad"], ignored, levels=4, sigma=1.0)
        assert targets["heatmap_lv0"].shape == (1, *a7.SHAPE)
    # Clean worker processes: this one has threads by now, and the test runs unattended in the batch job.
    loader = DataLoader(range(len(cache)), batch_size=16, collate_fn=cache.batch, num_workers=2,
                        multiprocessing_context="forkserver")
    seen = 0
    for batch in loader:
        assert torch.equal((~batch["points"][..., 0].isnan()).sum(1), batch["n_points"])
        seen += int(batch["n_points"].sum())
    assert seen == cache.record["peaks"]


@pytest.mark.parametrize("change", ["value", "label", "missing", "extra", "path"])
def test_verifier_catches_a_changed_package(done: tuple[Settings, dict[str, Any]], tmp_path: Path, change: str) -> None:
    """Even with matching checksums a changed number is found, because everything is recomputed from the planes."""
    s, _ = done
    copy = tmp_path / "package"
    shutil.copytree(s.package, copy)
    # One case is enough for the recomputation; the index is adapted by hand below.
    target = copy / "cases" / "D01" / ("dataPots_2mrad.csv" if change == "value" else "a8_sites.csv")
    text = target.read_text()
    if change == "value":
        head, tail = text.split(",", 1)
        target.write_text(f"{float(head) * 1.0001!r},{tail}")
    elif change == "label":
        target.write_text(text.replace(",peak,", ",unresolved,", 1))
    elif change == "missing":
        target.unlink()
    elif change == "extra":
        (copy / "notes.txt").write_text("x")
    else:
        (copy / "README.md").write_text("see /pscratch/x")
    manifest = json.loads((copy / "manifest.json").read_text())
    for asset in manifest["assets"]:
        path = copy / asset["path"]
        if path.is_file():
            asset |= {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    (copy / "manifest.json").write_text(json.dumps(manifest))
    names = sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (copy / "SHA256SUMS").write_text("".join(f"{sha256_file(copy / n)}  {n}\n" for n in names))
    problems = verify_package(copy, 1_000_000, workers=8)["problems"]
    expected = {"value": "source digest", "label": "labels or reasons", "missing": "missing",
                "extra": "index and files", "path": "machine-specific"}[change]
    assert problems and any(expected in p for p in problems), problems


def test_verifier_workers_refuse_closed_folders(done: tuple[Settings, dict[str, Any]]) -> None:
    s, _ = done
    with pytest.raises(PermissionError, match="package check"):
        verify_package(s.package, 1_000_000, workers=2, closed=(str(s.package / "cases" / "D01"),))
