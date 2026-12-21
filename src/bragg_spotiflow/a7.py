"""A7 Bragg-center labels on a native, linear ``dataPots`` plane (verbatim algorithm port).

Source: ``amdliman/DINOexploraNewDataset`` ``src/dinoexplora_pilot/a7.py`` at commit ``28ccdd4698c1bbb7`` (file SHA-256
``2b64d815d2dea528…``), itself a port of ``17_DINOexplora/src/explora4d/a7.py``. Algorithm, constants and their order
are unchanged; ``tests/test_data_guards.py`` checks bitwise parity with the source module and the legacy
fixtures. The rule:

1. ``py4DSTEM.preprocess.utils.get_maxima_2D`` on the float32 plane (:data:`MAXIMA_OPTIONS`); ``x`` is the row and
   ``y`` the column, in detector order.
2. A separate ``scipy.ndimage.gaussian_filter`` copy ``B`` with σ = 0.5 px. At the nearest pixel (``np.rint``) of each
   refined center, the median ``m`` and scaled MAD ``n = 1.4826 MAD`` of the 124 ring offsets ``9 <= dr² + dc² <= 49``
   (indices clamped at the border) give ``z = (B[ri, ci] - m) / n`` (``+inf`` for ``n = 0`` and positive height, else
   0) and ``I_G = max(0, bilinear(B, r, c) - m)``.
3. Accept ``z >= 7``, refined edge distance >= 2 px and radius strictly greater than
   ``r_DB = 1 + alpha_eff 1e-3 / (lambda dq)``. Every other candidate's nearest pixel enters the ignore mask.

.. code-block:: python

    result = detect_a7(plane, qx=qx, qy=qy, alpha_mrad=2.1, energy_kV=300.0)
    result.peaks[["row", "col", "z", "I_G"]], result.ignore_mask.sum()
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from py4DSTEM.preprocess.utils import get_maxima_2D
from scipy.ndimage import gaussian_filter

SHAPE = (256, 256)
CENTER = (128, 128)
DQ = 0.02
ENERGY_KV = 300.0
WAVELENGTH_A = 12398.4193 / np.sqrt(300000.0 * (300000.0 + 2 * 510998.95))
EXPECTED_Q = (np.arange(256) - 128) * DQ
MAXIMA_OPTIONS = {
    "sigma": 0.5,
    "minSpacing": 3,
    "subpixel": "poly",
    "minAbsoluteIntensity": 0,
    "minRelativeIntensity": 0,
    "relativeToPeak": 0,
    "edgeBoundary": 2,
    "maxNumPeaks": 100000,
}
Z_MIN = 7.0
PEAK_COLUMNS = ["row", "col", "z", "I_G"]
_dr, _dc = np.mgrid[-7:8, -7:8]
_radius2 = _dr**2 + _dc**2
RING_DR, RING_DC = _dr[(9 <= _radius2) & (_radius2 <= 49)], _dc[(9 <= _radius2) & (_radius2 <= 49)]


@dataclass(frozen=True)
class A7Result:
    """Accepted centers in detector order, their detector ranks and the separate Boolean ignore mask.

    Attributes
    ----------
    peaks : pd.DataFrame
        Columns :data:`PEAK_COLUMNS` (float64), in the detector's order; empty when nothing is accepted.
    detector_ranks : np.ndarray
        Zero-based index of each accepted center in the ``get_maxima_2D`` output.
    ignore_mask : np.ndarray
        ``SHAPE`` Boolean mask of the nearest pixels of rejected candidates.

    .. code-block:: python

        result = detect_a7(plane, qx=qx, qy=qy, alpha_mrad=2.0, energy_kV=300.0)
        len(result.peaks), result.detector_ranks[:3]
    """

    peaks: pd.DataFrame
    detector_ranks: np.ndarray
    ignore_mask: np.ndarray


def direct_beam_radius_px(alpha_mrad: float) -> float:
    """Direct-beam exclusion radius ``1 + alpha 1e-3 / (lambda dq)`` in pixels for an effective semiangle in mrad.

    Raises
    ------
    ValueError
        If ``alpha_mrad`` is not positive and finite.

    .. code-block:: python

        assert abs(direct_beam_radius_px(2.0) - 6.0794) < 1e-4
    """
    if not np.isfinite(alpha_mrad) or alpha_mrad <= 0:
        raise ValueError("A7 needs a positive finite convergence semi-angle in mrad")
    return float(alpha_mrad * 1e-3 / WAVELENGTH_A / DQ + 1.0)


def validate_plane(pots: np.ndarray, qx: np.ndarray, qy: np.ndarray, energy_kV: float) -> None:
    """Refuse a plane that is not a finite, nonnegative native 256 × 256 float32 map on the 300 kV, 0.02 Å⁻¹ grid.

    Raises
    ------
    ValueError
        On the first violated condition.

    .. code-block:: python

        validate_plane(plane, f["qx"][()].ravel(), f["qy"][()].ravel(), 300.0)
    """
    if pots.shape != SHAPE or pots.dtype != np.float32:
        raise ValueError("A7 requires a native 256 × 256 float32 dataPots plane")
    if not np.isfinite(pots).all() or np.any(pots < 0):
        raise ValueError("A7 requires finite nonnegative dataPots")
    if energy_kV != ENERGY_KV:
        raise ValueError("A7 requires the 300 kV calibration")
    for name, q in (("qx", qx), ("qy", qy)):
        if np.shape(q) != EXPECTED_Q.shape or not np.allclose(q, EXPECTED_Q, rtol=0, atol=1e-9):
            raise ValueError(f"A7 {name} must have zero at pixel 128 and spacing 0.02 Å⁻¹ per pixel")


def ring_statistics(blur: np.ndarray, ri: np.ndarray, ci: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and scaled MAD of the 124 ring samples around integer sites, with independently clamped indices.

    .. code-block:: python

        median, noise = ring_statistics(blur, np.array([128]), np.array([140]))
    """
    rr = np.clip(ri[:, None] + RING_DR, 0, blur.shape[0] - 1)
    cc = np.clip(ci[:, None] + RING_DC, 0, blur.shape[1] - 1)
    ring = blur[rr, cc].astype(np.float64)
    median = np.median(ring, axis=1)
    return median, 1.4826 * np.median(np.abs(ring - median[:, None]), axis=1)


def significance(blur: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Significance ``z`` at the nearest pixel and strength ``I_G`` at the bilinearly interpolated refined center.

    Raises
    ------
    ValueError
        If a refined center is non-finite or outside the grid.

    .. code-block:: python

        z, strength = significance(gaussian_filter(plane, 0.5), rows, cols)
    """
    rows, cols = np.asarray(rows, dtype=np.float64), np.asarray(cols, dtype=np.float64)
    h, w = blur.shape
    if not np.all((rows >= 0) & (rows <= h - 1) & (cols >= 0) & (cols <= w - 1)):
        raise ValueError("Nonfinite or out-of-grid refined A7 center")
    ri, ci = np.rint(rows).astype(int), np.rint(cols).astype(int)
    median, noise = ring_statistics(blur, ri, ci)
    height = blur[ri, ci].astype(np.float64) - median
    # A flat ring (zero MAD) makes any positive height infinitely significant.
    z = np.where(height > 0, np.inf, 0.0)
    np.divide(height, noise, out=z, where=noise > 0)

    r0 = np.clip(np.floor(rows).astype(int), 0, h - 2)
    c0 = np.clip(np.floor(cols).astype(int), 0, w - 2)
    fr, fc = rows - r0, cols - c0
    a = blur.astype(np.float64, copy=False)
    intensity = (
        a[r0, c0] * (1 - fr) * (1 - fc)
        + a[r0 + 1, c0] * fr * (1 - fc)
        + a[r0, c0 + 1] * (1 - fr) * fc
        + a[r0 + 1, c0 + 1] * fr * fc
    )
    return z, np.maximum(intensity - median, 0.0)


def accepted_sites(rows: np.ndarray, cols: np.ndarray, z: np.ndarray, radius_px: float) -> np.ndarray:
    """Boolean acceptance: ``z >= 7``, refined edge distance >= 2 px and radius from (128, 128) > ``radius_px``.

    .. code-block:: python

        keep = accepted_sites(rows, cols, z, direct_beam_radius_px(2.1))
    """
    edge = np.minimum.reduce([rows, cols, SHAPE[0] - 1 - rows, SHAPE[1] - 1 - cols])
    return (
        (z >= Z_MIN)
        & (edge >= MAXIMA_OPTIONS["edgeBoundary"])
        & (np.hypot(rows - CENTER[0], cols - CENTER[1]) > radius_px)
    )


def candidates(pots: np.ndarray) -> pd.DataFrame:
    """Every refined local maximum of a validated plane with its ``z`` and ``I_G``, in detector order.

    The A7 decision is :func:`accepted_sites` on these rows; :func:`detect_a7` is this function plus that decision. The
    label audit uses it to account for every center gained or lost when only the beam radius changes.

    Raises
    ------
    ValueError
        If the detector returns ``maxNumPeaks`` candidates (the cap was reached).

    .. code-block:: python

        table = candidates(plane)
        keep = accepted_sites(table["row"], table["col"], table["z"], direct_beam_radius_px(2.0))
    """
    peaks = get_maxima_2D(pots, **MAXIMA_OPTIONS)
    if len(peaks) >= MAXIMA_OPTIONS["maxNumPeaks"]:
        raise ValueError("A7 candidate cap reached")
    rows, cols = peaks["x"].astype(np.float64), peaks["y"].astype(np.float64)
    blur = gaussian_filter(pots, sigma=MAXIMA_OPTIONS["sigma"])
    z, strength = significance(blur, rows, cols)
    return pd.DataFrame({"row": rows, "col": cols, "z": z, "I_G": strength})


def detect_a7(pots: np.ndarray, *, qx: np.ndarray, qy: np.ndarray, alpha_mrad: float, energy_kV: float) -> A7Result:
    """Apply A7 to the original plane with the effective semiangle's beam mask.

    Parameters
    ----------
    pots : np.ndarray
        Native ``dataPots[:, :, t]``, float32, 256 × 256, finite and nonnegative. It is not modified.
    qx, qy : np.ndarray
        1-D detector axes (zero at pixel 128, 0.02 Å⁻¹ per pixel).
    alpha_mrad : float
        **Effective** convergence semiangle of the view.
    energy_kV : float
        Beam energy (300).

    Returns
    -------
    A7Result
        Accepted centers, their detector ranks and the rejected-site ignore mask.

    .. code-block:: python

        result = detect_a7(plane, qx=qx, qy=qy, alpha_mrad=2.0, energy_kV=300.0)
    """
    validate_plane(pots, qx, qy, energy_kV)
    radius = direct_beam_radius_px(alpha_mrad)
    table = candidates(pots)
    rows, cols, z = table["row"].to_numpy(), table["col"].to_numpy(), table["z"].to_numpy()
    keep = accepted_sites(rows, cols, z, radius)
    ignored = np.zeros(SHAPE, dtype=bool)
    ignored[np.rint(rows[~keep]).astype(int), np.rint(cols[~keep]).astype(int)] = True
    accepted = table[keep].reset_index(drop=True)
    return A7Result(accepted, np.flatnonzero(keep), ignored)
