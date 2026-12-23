"""Independent kinematic check of detector sites against the original structure files (never against ``dataPots``).

For one specimen: read the simulated atoms, recover the primitive translations directly from the atom positions, build
the reciprocal lattice, and compute ``|F_g|`` from one primitive cell with tabulated electron scattering factors and the
file's thermal amplitude. A reflection contributes near the flat plane ``qz = 0`` with a Gaussian of 0.05 1/Å (the
convention stated for the training targets by Munshi et al. 2022). Structure x is the detector row, y the column.

What it can and cannot show: it tells whether a lattice reflection with nonzero kinematic amplitude projects onto a
site. It ignores dynamical scattering, Ewald-sphere curvature, finite-thickness shape along qz, the simulation window
and pixel sampling, and it does not decide whether a reflection is visible in the CBED frame.

.. code-block:: python

    atoms, thermal = read_xyz(path)
    lattice = primitive_lattice(atoms)                       # (3, 3) rows in Å, or None
    refl = projected_reflections(atoms, lattice, thermal)    # row, col, gz, amplitude
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.round2.network import q_to_pixel

QZ_SIGMA = 0.05


def read_xyz(path: str | Path) -> tuple[np.ndarray, float]:
    """Atoms ``(Z, x, y, z)`` of a simulation cell and its (single) thermal RMS amplitude in Å.

    .. code-block:: python

        atoms, thermal = read_xyz(root / "unrotated/118/<uuid>.xyz")
    """
    lines = Path(path).read_text().splitlines()
    table = np.array([x for x in (line.split() for line in lines[2:]) if len(x) == 6], dtype=np.float64)
    if not len(table) or len(np.unique(table[:, 5])) != 1 or not np.all(table[:, 4] == 1):
        raise ValueError(f"{path}: expected full occupancy and one thermal amplitude")
    return table[:, :4], float(table[0, 5])


def primitive_lattice(atoms: np.ndarray, tolerance: float = 0.02) -> np.ndarray | None:
    """Three shortest non-coplanar translations that map the crystal onto itself, or ``None`` if not found.

    Candidate vectors join a central atom of the rarest species to its equals; a vector is kept if it moves every
    probe atom around the center onto an atom of the same species. In three dimensions the successive shortest
    independent lattice vectors form a primitive basis.

    .. code-block:: python

        primitive_lattice(atoms).shape   # (3, 3)
    """
    xyz, z = atoms[:, 1:], atoms[:, 0]
    middle = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))
    near = np.flatnonzero(np.linalg.norm(xyz - middle, axis=1) < 12.0)
    if len(near) < 4:
        return None
    species, counts = np.unique(z[near], return_counts=True)
    rare = np.flatnonzero(z == species[np.argmin(counts)])
    origin = xyz[rare[np.argmin(np.linalg.norm(xyz[rare] - middle, axis=1))]]
    order = near[np.argsort(np.linalg.norm(xyz[near] - origin, axis=1))]
    probe = order[:200]
    tree = cKDTree(xyz)
    reach = 0.5 * min(xyz[:, :2].max(axis=0) - xyz[:, :2].min(axis=0))
    vectors = xyz[rare] - origin
    length = np.linalg.norm(vectors, axis=1)
    keep = (length > 0.5) & (length < 40) & (np.abs(vectors[:, :2]).max(axis=1) < reach)
    basis: list[np.ndarray] = []
    lo, hi = xyz.min(axis=0) + 0.5, xyz.max(axis=0) - 0.5
    for v in vectors[keep][np.argsort(length[keep], kind="stable")]:
        trial = [*basis, v]
        if len(trial) == 2 and np.linalg.norm(np.cross(*trial)) < 0.5:
            continue
        if len(trial) == 3 and abs(np.linalg.det(np.array(trial))) < 1.0:
            continue
        moved = xyz[probe] + v
        inside = np.all((moved > lo) & (moved < hi), axis=1)
        if inside.sum() < min(20, len(probe) // 2):
            continue
        d, hit = tree.query(moved[inside])
        if (d < tolerance).all() and (z[hit] == z[probe][inside]).all():
            basis = trial
            if len(basis) == 3:
                return np.array(basis)
    return None


def scattering_factor(numbers: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Tabulated electron scattering factors ``(len(numbers), len(g))`` at ``|g|`` in 1/Å (Lobato, via py4DSTEM).

    .. code-block:: python

        scattering_factor(np.array([8, 26]), np.array([0.5, 1.0]))
    """
    from py4DSTEM.process.utils import single_atom_scatter

    out = []
    for n in numbers:
        atom = single_atom_scatter([int(n)], [1], np.asarray(g, np.float64), "A")
        atom.get_scattering_factor([int(n)], [1], np.asarray(g, np.float64), "A")
        out.append(np.asarray(atom.fe, np.float64))
    return np.array(out)


def projected_reflections(atoms: np.ndarray, lattice: np.ndarray, thermal: float, q_max: float = 2.56,
                          qz_max: float = 5 * QZ_SIGMA) -> pd.DataFrame:
    """Allowed reflections near ``qz = 0`` with detector position and kinematic amplitude per unit volume.

    .. code-block:: python

        projected_reflections(atoms, lattice, 0.078).nlargest(5, "amplitude")
    """
    inverse = np.linalg.inv(lattice)              # columns are reciprocal vectors: g = h @ inverse.T
    limits = [int(np.ceil(np.linalg.norm(a) * np.hypot(np.hypot(q_max, q_max), qz_max))) for a in lattice]
    h = np.array(list(itertools.product(*[range(-n, n + 1) for n in limits])), dtype=np.float64)
    g = h @ inverse.T
    use = (np.abs(g[:, 0]) <= q_max) & (np.abs(g[:, 1]) <= q_max) & (np.abs(g[:, 2]) <= qz_max)
    g = g[use & (np.linalg.norm(g, axis=1) > 1e-6)]
    xyz, z = atoms[:, 1:], atoms[:, 0]
    # One primitive cell near the middle of the crystal; the half-open cell counts boundary atoms once.
    origin = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0)) + 1e-3 * np.array([1.0, 1.7, 2.3])
    fractional = (xyz - origin) @ inverse
    cell = np.all((fractional >= 0) & (fractional < 1), axis=1)
    length = np.linalg.norm(g, axis=1)
    species = np.unique(z[cell])
    factors = scattering_factor(species, length)
    total = np.zeros(len(g), np.complex128)
    for f, n in zip(factors, species, strict=True):
        total += f * np.exp(-2j * np.pi * (g @ xyz[cell & (z == n)].T)).sum(axis=1)
    amplitude = np.abs(total) * np.exp(-2 * np.pi**2 * thermal**2 * length**2) / abs(np.linalg.det(lattice))
    rc = q_to_pixel(g[:, :2])
    return pd.DataFrame({"row": rc[:, 0], "col": rc[:, 1], "gz": g[:, 2], "amplitude_g": amplitude,
                         "amplitude": amplitude * np.exp(-0.5 * (g[:, 2] / QZ_SIGMA) ** 2)})


def strongest_within(sites: np.ndarray, reflections: pd.DataFrame, radius_px: float = 2.0) -> np.ndarray:
    """Largest kinematic amplitude of any reflection within ``radius_px`` of each site (0 if there is none).

    .. code-block:: python

        strongest_within(sites, reflections)
    """
    if not len(sites) or not len(reflections):
        return np.zeros(len(sites))
    amplitude = reflections["amplitude"].to_numpy(np.float64)
    hits = cKDTree(reflections[["row", "col"]].to_numpy(np.float64)).query_ball_point(sites, radius_px)
    return np.array([amplitude[k].max() if k else 0.0 for k in hits])


def strength_calibration(refs: np.ndarray, strength: np.ndarray, reflections: pd.DataFrame) -> tuple[float, float]:
    """``(k, limit)`` of a frame: expected strength is ``k * amplitude``; ``limit`` is the weak end of A7's references.

    ``k`` is the median ``I_G / amplitude`` over the stronger half of the references, so weak references are tested
    against a scale they did not set. ``limit`` is the 5th percentile of the accepted ``I_G``. NaN without a usable
    reference.

    .. code-block:: python

        k, limit = strength_calibration(ref_rc, i_g, reflections)
        supported = k * strongest_within(sites, reflections) >= limit
    """
    if not len(refs):
        return float("nan"), float("nan")
    amplitude = strongest_within(refs, reflections)
    use = (strength >= np.median(strength)) & (amplitude > 0)
    if not use.any():
        return float("nan"), float("nan")
    return float(np.median(strength[use] / amplitude[use])), float(np.quantile(strength, 0.05))
