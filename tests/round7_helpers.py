"""Synthetic archives and small tables for the Round 7 tests; nothing here touches a real array.

.. code-block:: python

    archive = Archive.make(tmp_path_factory.mktemp("archive"))
    s = archive.copy(tmp_path, monkeypatch).settings()
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round3.scoring import close_pairs
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round5.curves import SITE_GROUPS
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.scoring import SplitTables
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7 import scoring as SC
from bragg_spotiflow.round7.launch import OVERRIDES
from bragg_spotiflow.round7.settings import Settings, load_settings
from bragg_spotiflow.round7.smoke import make_archive, smoke_config

DEPTHS = 2


def use_real_archive(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Production settings on a new runs folder with links to the real earlier runs and caches; output goes to ``runs``.

    .. code-block:: python

        use_real_archive(tmp_path / "runs", monkeypatch)
        s = load_settings()
    """
    for name in (*OVERRIDES, "BRAGG_SPOTIFLOW_RUNS"):
        monkeypatch.delenv(name, raising=False)
    runs.mkdir()
    for old in load_settings().layout.root.parent.iterdir():
        if old.name == "cache" or (old.name.startswith("sf-bragg-") and "round7" not in old.name):
            (runs / old.name).symlink_to(old)
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(runs))


class Archive:
    """A synthetic archive with its older run records below ``home``.

    .. code-block:: python

        archive.edit_catalog(lambda t: t.assign(row_id=0))
    """

    def __init__(self, home: Path) -> None:
        self.home, self.data = home, home / "data"
        self.config: dict[str, Any] | None = None

    @classmethod
    def make(cls, home: Path) -> Archive:
        """Write a new archive with two depths."""
        make_archive(home, depths=DEPTHS)
        return cls(home)

    def copy(self, target: Path, monkeypatch: pytest.MonkeyPatch) -> Archive:
        """An independent copy (stacks are hard links) that the environment points at."""
        def place(src: str, dst: str) -> None:
            os.link(src, dst) if src.endswith(".h5") else shutil.copy2(src, dst)

        shutil.copytree(self.home, target / "archive", copy_function=place)
        out = Archive(target / "archive")
        for name, value in {"BRAGG_ROUND7_DATA": out.data, "BRAGG_ROUND7_LATTICE": out.home / "lattice",
                            "BRAGG_SPOTIFLOW_RUNS": out.home / "runs"}.items():
            monkeypatch.setenv(name, str(value))
        out.config = smoke_config(out.home, DEPTHS)                 # the identity before a test changes anything
        return out

    def settings(self, **census: Any) -> Settings:
        """Settings of this archive; keywords replace entries of the ``census`` block."""
        path = self.home / "round7.yaml"
        config = self.config | {"census": self.config["census"] | census}
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return load_settings(path)

    def folder(self, kind: str) -> Path:
        """Root of the original (``U``) or the rotated archive."""
        return self.data / self.config["data"]["roots"]["unrotated_main" if kind == "U" else "rotated_main"]

    def edit_catalog(self, change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
        """Replace the rotation catalog by ``change(catalog)``; its fingerprint is declared again."""
        from bragg_spotiflow.config import sha256_file

        path = self.folder("U") / self.config["data"]["rotation_catalog"]
        change(pd.read_pickle(path)).to_pickle(path)
        self.config["census"]["fingerprints"]["rotation_catalog"] = sha256_file(path)


def sites_of(points: Sequence[Sequence[float]], **more: Sequence[Any]) -> pd.DataFrame:
    """A table with ``row`` and ``col`` and further columns.

    .. code-block:: python

        sites_of([[100, 100], [100, 103]], I_G=[2.0, 1.0])
    """
    rc = np.asarray(points, np.float64).reshape(-1, 2)
    return pd.DataFrame({"row": rc[:, 0], "col": rc[:, 1], **more})


def same(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two flat records agree, NaN equal to NaN.

    .. code-block:: python

        same({"x": float("nan")}, {"x": float("nan")})        # True
    """
    return a.keys() == b.keys() and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True) for k in a)


def tiny_round7(root: Path) -> Settings:
    """Production settings that write below ``root``: batches of two frames, a checkpoint after every update.

    .. code-block:: python

        s = tiny_round7(tmp_path)
    """
    import copy
    from dataclasses import replace

    s = load_settings()
    v2, r7 = copy.deepcopy(s.v2), copy.deepcopy(s.r7)
    v2["paths"]["runs_root"] = str(root)
    v2["train"] |= {"effective_batch": 2, "microbatch": 2, "num_workers": 0}
    r7["training"]["checkpoint_every_updates"], r7["resources"]["pace_check_updates"] = 1, 1
    layout = replace(s.layout, root=root / "round7", source=root / "v2", round3=root / "round3", round4=root / "round4",
                     round5=root / "round5")
    return replace(s, v2=v2, r7=r7, layout=layout, a8_root=root / "a8", package=root / "package")


def tiny_part(s: Settings, parents: int = 4) -> Any:
    """A training part of synthetic frames: every parent with U, Z and F at one depth and three angles.

    .. code-block:: python

        tiny_part(s).frames.groupby("kind").size()        # 12 each
    """
    from round3_helpers import write_split

    from bragg_spotiflow.round7.arrays import Part

    keys = [(f"p{p}", k, a) for p in range(parents) for k in ("U", "Z", "F") for a in (1, 2, 4)]
    labels, inputs = write_split(s, "train", n=len(keys), seed=0)
    assert labels.frames["alpha_mrad"].tolist() == [a for _, _, a in keys]
    frames = labels.frames.assign(frame=np.arange(len(keys)), parent_uuid=[p for p, _, _ in keys],
                                  kind=[k for _, k, _ in keys], child_uuid=[f"{p}-{k}" for p, k, _ in keys])
    part = Part("train", frames, labels, s.layout.root, 1e-4, 2.0)
    part.__dict__["windows"] = np.asarray(inputs, np.float32)
    return part


# ----------------------------------------------------------------------------------------------- tables of a few frames


BRIGHT = 0.9                                                 # intensity limit of a bright detection, see with_kernels


def with_kernels(s: Settings) -> Settings:
    """Write a calibration whose percentiles equal the values: bright means I of at least 0.9.

    .. code-block:: python

        s = with_kernels(tiny_round7(tmp_path))
    """
    grid, one = np.linspace(0, 1, 101), {a: np.array([[0, 0]]) for a in (1, 2, 4)}
    grids = {x: dict.fromkeys(one, grid) for x in ("I", "C")}
    Kernels(1e-4, 2.0, 0.8, one, one, grids, dict.fromkeys(one, 0.5)).save(s.layout.measure / "kernels.npz")
    return s


@dataclass
class World:
    """The tables of a few frames in the form that both implementations read."""

    frames: pd.DataFrame
    sites: pd.DataFrame
    unresolved: pd.DataFrame
    proposals: pd.DataFrame

    def context(self) -> SplitTables:
        pairs = close_pairs(self.sites, len(self.frames), 5.0, [0, 2, 2.5, 3, 4, 5])
        refs = self.sites.assign(family=self.frames["family"].to_numpy()[self.sites["frame"]])
        n = int(self.frames["family"].max()) + 1
        ctx = SC4.Context("primary", Labels("primary", self.frames, refs, self.unresolved, None), self.frames, refs,
                          pairs, n)
        return SplitTables(ctx, self.frames["alpha_mrad"].to_numpy(np.float64), None)

    def matched(self, s: Settings, radius: float = 2.0) -> tuple[SplitTables, pd.DataFrame]:
        t = self.context()
        return t, SC.match_fit(s, t, self.proposals, radius)

    def replay(self, kind: str, radius: float = 2.0) -> R.Replay:
        """The same tables through the independent implementation."""
        data = {"frames": self.frames, "sites": self.sites.assign(all=True), "unresolved": self.unresolved,
                "limits": {str(a): {"I": {"p90": BRIGHT}} for a in (1, 2, 4)}}
        t = self.proposals
        own = t.iloc[np.lexsort((t["anchor_col"], t["anchor_row"], -t["score"], t["frame"]))]
        n = len(self.frames)
        return R.replay(own, R.match_all(own, data, radius, range(n)), data, R.close_pairs(data, 2.5, 4.0), kind,
                        radius, np.ones(n, bool))

    def copied(self, times: Sequence[int]) -> World:
        """Every family ``times[f]`` times, as separate frames of separate families."""
        frames, tables, family = [], {k: [] for k in ("sites", "unresolved", "proposals")}, 0
        for f, k in enumerate(times):
            for _ in range(k):
                for i in np.flatnonzero(self.frames["family"] == f):
                    for name, parts in tables.items():
                        t = getattr(self, name)
                        parts.append(t[t["frame"] == i].assign(frame=len(frames)))
                    frames.append(self.frames.iloc[i].to_dict() | {"family": family})
                family += 1
        return World(pd.DataFrame(frames), *(pd.concat(p, ignore_index=True) for p in tables.values()))


def table_of(rows: Sequence[tuple[int, float, float, float]], level: Sequence[float] | None = None) -> pd.DataFrame:
    """Proposals from ``(frame, row, col, score)``; ``level`` is their intensity I (NaN = undefined)."""
    t = pd.DataFrame(rows, columns=["frame", "row", "col", "score"]).sort_values("frame", kind="stable")
    level = np.zeros(len(t)) if level is None else np.asarray(level, float)
    return t.assign(site=t.groupby("frame").cumcount(), anchor_row=t["row"].round().astype(int),
                    anchor_col=t["col"].round().astype(int), suppressor_2=-1, status=np.int8(0), I=level, C=level,
                    valid_I=np.isfinite(level), valid_C=np.isfinite(level), lattice_px=np.nan).reset_index(drop=True)


def sites_table(rows: Sequence[tuple[int, float, float]], **groups: Any) -> pd.DataFrame:
    """Accepted sites from ``(frame, row, col)``; all of them are weak unless stated otherwise."""
    t = pd.DataFrame(rows, columns=["frame", "row", "col"])
    default = dict.fromkeys(SITE_GROUPS, False) | {"weak": True, "below_cutoff_weak": False, "undefined_weak": False}
    return t.assign(**default | groups)


def frames_table(kinds: Sequence[str], families: Sequence[int] | None = None, alpha: int = 1) -> pd.DataFrame:
    n = len(kinds)
    return pd.DataFrame({"frame": range(n), "family": range(n) if families is None else list(families),
                         "kind": list(kinds), "alpha_mrad": alpha, "thickness_band": "20-100", "crowding": "low",
                         "system": "cubic"})


NOTHING = pd.DataFrame({"frame": np.empty(0, int), "row": np.empty(0), "col": np.empty(0)})
