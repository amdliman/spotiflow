"""Scoring references of the validation parts: sites with strength, measured classes and neighbors, and close pairs.

They depend on labels and calibration only and are frozen with the protocol, before any prediction exists.

.. code-block:: python

    save_contexts(s, ["primary", "additional"])
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.census import write_table
from bragg_spotiflow.round7.settings import Settings

FLAGS = ("bright", "brightest", "bright_C", "visible", "valid_I", "valid_C")


def make_context(s: Settings, part: Part, families: Sequence[str]) -> SC4.Context:
    """Sites with strength ranks, neighbors, measured classes and close pairs of a part.

    ``families`` fixes the family index, so that primary and additional tables count the same families. Unmatched
    parents get no index and are scored apart.

    .. code-block:: python

        make_context(s, load_part(s, "primary"), families).refs[["weak", "visible", "bright_ref"]].mean()
    """
    known = {f: i for i, f in enumerate(families)}
    index = part.frames["family_id"].map(known)
    part.labels.frames = part.frames.assign(family=index.fillna(len(families)).astype(np.int64))
    ctx = SC4.build_context(s, part.name, None, part.labels)
    measured = pd.read_parquet(s.layout.references / f"{part.name}_measured.parquet")
    if len(measured) != len(ctx.refs):
        raise RuntimeError(f"{part.name}: measured sites and labels differ in number")
    percentile, refs = ctx.refs["percentile"].to_numpy(), ctx.refs
    refs["measured_I"], refs["measured_C"] = measured["I"].to_numpy(), measured["C"].to_numpy()
    for name in FLAGS:
        refs[name] = measured[name].to_numpy()
    refs["bright_ref"] = refs["bright"]
    refs["strong_quarter"], refs["strong_decile"] = percentile <= 0.25, percentile <= 0.10
    refs["visible_weak"] = refs["visible"] & refs["weak"]
    refs["below_cutoff_weak"] = refs["weak"] & refs["valid_C"] & ~refs["visible"]
    refs["undefined_weak"] = refs["weak"] & ~refs["valid_C"]
    e, counts = s.r5["evaluation"], np.bincount(refs["frame"].to_numpy(), minlength=len(ctx.frames))
    edges = np.asarray(e["crowding_edges"], float)
    names = np.array([f"{a:g}-{b:g}" for a, b in itertools.pairwise(edges)] + [f">={edges[-1]:g}"], object)
    ctx.frames = ctx.frames.assign(
        accepted_sites=counts, crowding=names[np.searchsorted(edges, counts, side="right") - 1],
        thickness_band=SC4.thickness_band(ctx.frames["thickness_A"].to_numpy(), e["thickness_bands_A"]))
    ctx.n_families = len(families)
    return ctx


def save_contexts(s: Settings, names: Sequence[str]) -> list[Path]:
    """Write sites, pairs and scoring frames of the validation parts. No prediction is needed for them.

    .. code-block:: python

        save_contexts(s, ["primary", "additional"])
    """
    primary = pd.read_parquet(s.layout.manifest / "primary.parquet", columns=["family_id"])
    families = sorted(primary["family_id"].unique())
    out = []
    for name in names:
        ctx = make_context(s, load_part(s, name), families)
        out += [write_table(s.layout.references / f"{name}_sites.parquet", ctx.refs.drop(columns=["frame_id"])),
                write_table(s.layout.references / f"{name}_frames.parquet", ctx.frames),
                write_table(s.layout.references / f"{name}_unresolved.parquet",
                            ctx.labels.unresolved.drop(columns=["frame_id"])),
                write_table(s.layout.pairs / f"{name}.parquet", ctx.pairs)]
    return out


__all__ = ["make_context", "save_contexts"]
