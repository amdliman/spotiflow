"""Recover periodic parent cells from the catalog portion of the original generation shards.

.. code-block:: python

    recover_parents(settings, crystals, archive)
"""

from __future__ import annotations

import hashlib
import io
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
from pandas.compat.pickle_compat import Unpickler

from bragg_spotiflow.config import sha256_file
from bragg_spotiflow.round2.settings import Settings


class SupercellBlock(Exception):
    """Start of the large simulation arrays after the parent metadata."""


class CatalogReader(io.BufferedReader):
    """Read only the small metadata frames of the legacy protocol-4 pandas pickle."""

    def read(self, size: int = -1) -> bytes:
        """Stop before the first bulk array payload.

        .. code-block:: python

            reader.read(8)
        """
        if size > 100_000:
            raise SupercellBlock
        return super().read(size)


def shard_parents(path: Path, uuids: set[str]) -> dict[str, tuple]:
    """Select joined UUID, material ID and parent structure from the original column blocks.

    This dataset uses blocks of 100 rows and APPENDS batches of 1000 values. Check the row
    alignment against the independently stored XYZ filename, material ID and atom list.
    Stop before the supercell buffers. No large simulation shard is materialized.

    .. code-block:: python

        parents = shard_parents(shard, {uuid})
    """
    from pymatgen.core import Structure

    with CatalogReader(io.FileIO(path)) as source:
        loader = Unpickler(source)
        try:
            loader.load()
        except SupercellBlock:
            pass
        headers = [v for v in loader.memo.values() if isinstance(v, list) and len(v) == 1000
                   and isinstance(v[0], str) and isinstance(v[600], Structure)]
        identities = [v for v in loader.metastack if len(v) >= 400 and isinstance(v[0], UUID)]
        if len(headers) != 1 or len(identities) != 1:
            raise ValueError(f"{path.name}: unsupported generation-shard column layout")
        block, identity = headers[0], identities[0]
        out = {}
        for i, uuid in enumerate(identity[:100]):
            if str(uuid) in uuids:
                if identity[i + 100] != f"{uuid}.xyz" or identity[i + 300].name != f"{uuid}.xyz":
                    raise ValueError(f"{uuid}: shard identity columns disagree")
                out[str(uuid)] = block[i], block[i + 600], block[i + 500]
        if out.keys() != uuids:
            raise ValueError(f"{path.name}: missing parent UUIDs {uuids - out.keys()}")
        size = source.tell()
        with path.open("rb") as catalog:
            prefix_hash = hashlib.sha256(catalog.read(size)).hexdigest()
        return {u: (*v, size, prefix_hash) for u, v in out.items()}


def recover_parents(s: Settings, records: list[dict], archive: Path) -> None:
    """Verify parent symmetry and the legacy lattice convention for the requested UUIDs.

    .. code-block:: python

        recover_parents(settings, crystals, archive)
    """
    # Legacy pickles require pymatgen. Reuse the site's installed crystallography libraries.
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = Path(s.v2["environment"]["prefix"]).parent / "abTEM/lib" / pyver
    if str(site / "site-packages") not in sys.path:
        sys.path.append(str(site / "site-packages"))
    import spglib
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifParser, CifWriter

    root = Path(s.v2["paths"]["data_root"])
    index = root.parent.parent / "structures_corrected_v1/manifest.csv"
    audit_path = s.layout.project.parent / "18_GenerateData/lattice_audit/lattice_audit.csv"
    ids = {r["uuid"] for r in records}
    locations = pd.read_csv(index).set_index("uuid").loc[sorted(ids)]
    audit = pd.read_csv(audit_path).set_index("uuid").loc[sorted(ids)]
    scan_path = audit_path.with_name("lattice_scan.csv")
    scan = pd.read_csv(scan_path).set_index("uuid").loc[sorted(ids)]
    source_hashes = {p.name: sha256_file(p) for p in (index, audit_path, scan_path)}
    for shard, group in locations.groupby("shard"):
        parents = shard_parents(root / "unrotated" / shard, set(group.index))
        for r in (r for r in records if r["uuid"] in parents):
            uuid = r["uuid"]
            mid, original, zs, prefix_bytes, prefix_sha = parents[uuid]
            matrix = original.lattice.matrix
            scan_row = scan.loc[uuid]
            recorded_matrix = [[scan_row[f"M{i}{j}"] for j in range(3)] for i in range(3)]
            np.testing.assert_allclose(matrix, recorded_matrix, atol=1e-9, rtol=0)
            sites = np.array([site.frac_coords for site in original])
            if any(list(site.species.as_dict().values()) != [1] for site in original):
                raise ValueError(f"{uuid}: disordered parent needs occupancy-aware handling")
            numbers = [next(iter(site.species)).Z for site in original]
            elements = [next(iter(site.species)).symbol for site in original]
            if (mid != r["material_id"] or mid != locations.loc[uuid, "mat_id"] or mid != audit.loc[uuid, "mat_id"]
                    or Counter(elements) != r["catalog_counts"] or not np.array_equal(zs, numbers)):
                raise ValueError(f"{uuid}: parent join or composition failed")
            parent = Structure(Lattice(matrix), elements, sites)
            # The prior UUID-specific fit established which matrix reproduces the written positions.
            cell = spglib.get_symmetry_dataset((matrix, sites, numbers), symprec=0.01, angle_tolerance=5)
            written = spglib.get_symmetry_dataset((matrix.T, sites, numbers), symprec=0.01, angle_tolerance=5)
            history = audit.loc[uuid]
            if history.fit_transpose != 1 or history.sg_source != cell.number or history.sg_written != written.number:
                raise ValueError(f"{uuid}: prior generation audit differs from periodic calculation")
            cif = archive / "structures" / f"{uuid}_parent.cif"
            CifWriter(parent, significant_figures=10).write_file(cif)
            restored = CifParser(cif, frac_tolerance=0).parse_structures(primitive=False)[0]
            reread_cell = (restored.lattice.matrix, restored.frac_coords, restored.atomic_numbers)
            reread = spglib.get_symmetry_dataset(reread_cell, symprec=0.01, angle_tolerance=5)
            np.testing.assert_allclose(restored.lattice.metric_tensor, parent.lattice.metric_tensor, atol=1e-7, rtol=0)
            for z in set(numbers):
                before = sites[np.array(numbers) == z]
                after = restored.frac_coords[np.array(restored.atomic_numbers) == z]
                distances = parent.lattice.get_all_distances(before, after)
                nearest = np.argmin(distances, axis=1)
                if len(set(nearest)) != len(before) or distances.min(axis=1).max() > 1e-6:
                    raise ValueError(f"{uuid}: CIF coordinate mismatch for atomic number {z}")
            if r["xyz_site_count"] != int(locations.loc[uuid, "atoms_legacy"]):
                raise ValueError(f"{uuid}: XYZ atom total differs from original generation audit")
            if reread.number != cell.number or Counter(restored.atomic_numbers) != Counter(numbers):
                raise ValueError(f"{uuid}: exported CIF symmetry/composition readback")
            # Check the prior indexed beam-line direction against the actual lattice, without assuming its sign.
            import json

            uvw = np.array(json.loads(scan_row.zone_written), dtype=int)
            uvw //= np.gcd.reduce(np.abs(uvw))
            if uvw[np.flatnonzero(uvw)[0]] < 0:
                uvw = -uvw
            direction = uvw @ matrix.T
            misalignment = np.degrees(np.arcsin(np.linalg.norm(direction[:2]) / np.linalg.norm(direction)))
            np.testing.assert_allclose(misalignment, scan_row.zone_written_off_deg, atol=1e-6, rtol=0)
            conventional = Lattice(cell.std_lattice)
            r["parent_cell"] = {
                "generation_shard": f"unrotated/{shard}", "uuid_column": uuid, "material_id": mid,
                "archived_cif": str(cif.relative_to(archive)), "cif_sha256": sha256_file(cif),
                "metadata_prefix_bytes": prefix_bytes, "metadata_prefix_sha256": prefix_sha,
                "local_evidence_sha256": source_hashes,
                "derived_legacy_beam_line_uvw": uvw.tolist(), "legacy_beam_line_off_deg": float(misalignment),
                "zone_evidence": "local lattice_scan.csv + angle of uvw @ M.T to simulation Cartesian z; line unsigned",
                "source_setting": "as stored in generation shard", "source_lattice_rows_A": matrix.tolist(),
                "source_lengths_A": list(parent.lattice.abc), "source_angles_deg": list(parent.lattice.angles),
                "setting": "spglib standardized conventional", "lengths_A": list(conventional.abc),
                "angles_deg": list(conventional.angles), "sg_symbol": cell.international, "sg_number": int(cell.number),
                "hall_symbol": cell.hall, "setting_choice": cell.choice, "symprec_A": 0.01, "angle_tolerance_deg": 5,
                "spglib": spglib.__version__, "pymatgen": version("pymatgen"),
                "catalog_agreement": cell.number == r["sg_number"], "cif_readback_verified": True,
                "cif_site_roundtrip_tol_A": 1e-6,
                "written_periodic_sg_symbol": written.international, "written_periodic_sg_number": int(written.number),
                "legacy_transpose_fit_fraction": float(history.fit_transpose),
                "legacy_source_fit_fraction": float(history.fit_rows), "metric_change": float(history.metric_change),
                "legacy_evidence": "18_GenerateData/lattice_audit/lattice_audit.csv, exact UUID",
                "xyz_coordinate_outliers_in_prior_audit": int(locations.loc[uuid, "xyz_corrupted_atoms"]),
            }
            r["provenance"]["parent_cell"] = "generation shard parent sites, spglib symmetry and CIF readback"
