"""The write guard of the tests, exercised on temporary sentinels only.

A sentinel stands for a finished run: it lies in a second temporary folder that is taken out of the allowed ones.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import write_guard as G
from rotated_helpers import tiny_study
from round3_helpers import tiny_settings, write_split
from round7_helpers import tiny_round7

from bragg_spotiflow.config import load_config, write_json
from bragg_spotiflow.round3.frames import cache_directory

CONTENT = "finished run"


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """An allowed folder and a sentinel run beside it that is closed for writing."""
    free, closed = tmp_path / "free", tmp_path / "closed"
    free.mkdir()
    (closed / "train").mkdir(parents=True)
    (closed / "train" / "peaks.npy").write_text(CONTENT)
    monkeypatch.setenv(G.ROOTS, str(free))
    monkeypatch.setattr(G, "_tools", [Path("/dev"), Path("/proc")])
    return free, closed


def untouched(closed: Path) -> bool:
    return [p.name for p in closed.rglob("*")] == ["train", "peaks.npy"] and (
        closed / "train" / "peaks.npy").read_text() == CONTENT


WRITERS: dict[str, Callable[[Path], object]] = {
    "text": lambda d: (d / "peaks.npy").write_text("x"),
    "append": lambda d: open(d / "peaks.npy", "a"),
    "update": lambda d: open(d / "peaks.npy", "r+"),
    "json": lambda d: write_json(d / "cache.json", {}),
    "numpy": lambda d: np.save(d / "peaks.npy", np.ones(2)),
    "memmap": lambda d: np.lib.format.open_memmap(d / "x.npy", mode="w+", dtype=np.int8, shape=(3,)),
    "parquet": lambda d: pd.DataFrame({"a": [1]}).to_parquet(d / "t.parquet"),
    "torch": lambda d: torch.save({}, d / "x.pt"),
    "hdf5": lambda d: h5py.File(d / "x.h5", "w"),
    "folder": lambda d: (d / "new").mkdir(),
    "remove": lambda d: (d / "peaks.npy").unlink(),
    "rename": lambda d: (d / "peaks.npy").rename(d / "other.npy"),
    "tree": lambda d: shutil.rmtree(d),
    "link": lambda d: (d / "link").symlink_to(d / "peaks.npy"),
    "mode": lambda d: (d / "peaks.npy").chmod(0o600),
    "low level": lambda d: os.open(d / "peaks.npy", os.O_WRONLY)}


@pytest.mark.parametrize("name", WRITERS)
def test_no_writer_reaches_a_finished_run(places: tuple[Path, Path], name: str) -> None:
    free, closed = places
    with pytest.raises(G.OutsideTemporary):
        WRITERS[name](closed / "train")
    (free / "link").symlink_to(closed)                                  # neither through a link nor with ..
    for way in (free / "link" / "train", free / ".." / "closed" / "train"):
        with pytest.raises(G.OutsideTemporary):
            WRITERS[name](way)
    assert untouched(closed)


def test_a_hard_link_to_a_finished_run_is_refused_and_reading_is_not(places: tuple[Path, Path]) -> None:
    free, closed = places
    with pytest.raises(G.OutsideTemporary):
        os.link(closed / "train" / "peaks.npy", free / "peaks.npy")
    (closed / "train").mkdir(exist_ok=True)                             # changes nothing
    (free / "kept").symlink_to(closed)
    (free / "kept").unlink()                                            # removes the link and not its target
    assert untouched(closed)


def test_a_fresh_folder_is_new_and_temporary(places: tuple[Path, Path]) -> None:
    free, closed = places
    made = G.fresh_folder(free / "a8" / "train")
    assert made.is_dir() and G.fresh_folder(made) == made               # its own folder may be written again
    (free / "a8" / "other").mkdir()
    with pytest.raises(FileExistsError, match="never replace"):
        G.fresh_folder(free / "a8" / "other")
    (free / "link").symlink_to(closed)
    (free / "dangling").symlink_to(free / "nothing")
    for bad in (closed / "new", free / "link" / "new", free / "a8" / ".." / "new", free / ".." / "closed" / "new"):
        with pytest.raises(G.OutsideTemporary):
            G.fresh_folder(bad)
    with pytest.raises(FileExistsError):
        G.fresh_folder(free / "dangling")
    assert untouched(closed) and not (free / "new").exists()


def test_a_forgotten_path_of_the_settings_cannot_replace_a_cache(places: tuple[Path, Path]) -> None:
    """The incident of 2026-12-29 again, with a sentinel in the place of the A8 run."""
    free, closed = places
    s = tiny_settings(load_config(), free)
    with pytest.raises(G.OutsideTemporary):
        write_split(replace(s, a8_root=closed), "train", n=3, seed=0)
    assert untouched(closed)
    write_split(s, "train", n=3, seed=0)
    kept = cache_directory(s, "validation")
    kept.mkdir(parents=True)                                             # a cache that no helper of the tests wrote
    with pytest.raises(FileExistsError):
        write_split(s, "validation", n=3, seed=0)
    assert not list(kept.iterdir())


def test_the_small_studies_name_no_real_run_for_writing(tmp_path: Path) -> None:
    for s in (tiny_round7(tmp_path / "a"), tiny_study(tmp_path / "b")):
        for path in (s.a8_root, s.layout.root, s.package, s.layout.measure, Path(s.v2["paths"]["runs_root"]),
                     *(cache_directory(s, split) for split in ("train", "validation", "test"))):
            assert tmp_path in path.parents, path


def write(path: str) -> str:
    try:
        Path(path).write_text("x")
    except PermissionError as e:
        return type(e).__name__
    return "written"


def test_child_and_worker_processes_are_guarded(places: tuple[Path, Path]) -> None:
    _, closed = places
    # A child knows the system's temporary folder as allowed, so it is asked about a place that no test may write.
    code = f"import write_guard as g; print(g._installed, g.inside({str(Path.home() / 'sentinel')!r}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.split() == ["True", "False"]
    with ProcessPoolExecutor(1, mp_context=get_context("fork")) as pool:
        assert pool.submit(write, str(closed / "train" / "peaks.npy")).result() == "OutsideTemporary"
    assert untouched(closed)


def test_a_child_with_the_code_of_this_project_needs_a_temporary_runs_folder(
        places: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    free, closed = places
    monkeypatch.delenv(G.RUNS, raising=False)
    for env in (None, dict(os.environ), dict(os.environ) | {G.RUNS: str(closed)}):
        with pytest.raises(G.OutsideTemporary, match="needs a temporary"):
            subprocess.run([sys.executable, "-m", "bragg_spotiflow.rotated", "status"], env=env, check=False)
    env = dict(os.environ) | {G.RUNS: str(free)}
    assert subprocess.run([sys.executable, "-c", "import bragg_spotiflow"], env=env, check=False).returncode == 0


def test_no_test_reaches_the_real_scheduler(places: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    free, closed = places
    (free / "sbatch").write_text("#!/bin/sh\necho 7\n")
    (free / "sbatch").chmod(0o700)
    monkeypatch.setenv("PATH", f"{free}:{os.environ['PATH']}")
    assert subprocess.run(["sbatch", "job"], capture_output=True, text=True, check=True).stdout == "7\n"
    monkeypatch.setenv(G.ROOTS, str(closed))                            # now the same program counts as a real one
    with pytest.raises(G.OutsideTemporary, match="real scheduler"):
        subprocess.run(["sbatch", "job"], check=False)
