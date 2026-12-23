# E1 six-frame CBED and crystal audit

| Case | Material | Source formula | Crystal system | Parent H–M (No.) | Legacy periodic H–M (No.) | Parent composition, at.% | mrad / Å | TP / FP / FN |
|---|---|---|---|---|---|---|---|---|
| 01 | mp-1203147 | Na3Gd(PO4)2 | monoclinic | C2/c (15) | P-1 (2) | Na 21.43, Gd 7.14, P 14.29, O 57.14 | 1 / 60 | 327 / 274 / 199 |
| 02 | mp-1208587 | Ta11(SiSe4)2 | orthorhombic | Pnnm (58) | Pnnm (58) | Ta 52.38, Si 9.52, Se 38.10 | 2 / 80 | 289 / 125 / 298 |
| 03 | mp-505531 | FeS | tetragonal | P4/nmm (129) | P4/nmm (129) | Fe 50.00, S 50.00 | 4 / 380 | 147 / 19 / 13 |
| 04 | mp-1209240 | SO5 | orthorhombic | P2_12_12_1 (19) | P2_12_12_1 (19) | S 16.67, O 83.33 | 1 / 320 | 440 / 377 / 124 |
| 05 | mp-1203147 | Na3Gd(PO4)2 | monoclinic | C2/c (15) | P-1 (2) | Na 21.43, Gd 7.14, P 14.29, O 57.14 | 2 / 420 | 233 / 234 / 283 |
| 06 | mp-1187218 | Ta3C | hexagonal | P6_3/mmc (194) | P2_1/m (11) | Ta 75.00, C 25.00 | 4 / 60 | 402 / 73 / 70 |

## Crystal and acquisition evidence

The original master_simulation.pkl supplies each material ID, formula, parent system, number, Hermann–Mauguin symbol, acquisition recipe and parent atomic numbers. Counts from atomic_numbers agree with full_formula. Parent percentages are 100 × element count / all parent atoms. crystals.json and crystals.csv list the reduced ratios, full finite-XYZ counts, percentages, both UUIDs, family, stack, catalog row, zero-based depth, thickness, energy and q spacing.

The local generation shards store periodic parent unit cells. For each UUID the parent sites and atomic numbers were checked against the catalog. spglib used 0.01 Å and 5° tolerances. parent_cell gives the original lattice matrix and the standardized conventional cell lengths (Å) and angles (degrees). The full-site parent CIFs preserve the input setting. Each was reopened and its symmetry and composition were recalculated. The original Prismatic XYZ files are also included in the ZIP. structures/ paths resolve from the unpacked archive.

The legacy builder transposed the parent lattice. A prior UUID-based fit to the supercell positions selected this convention. Its measured fit fraction and evidence path are in parent_cell. We independently recalculated the two periodic symmetries. Cases 01 and 05 give P-1 (2) and case 06 gives P2_1/m (11) in the legacy geometry. The other three agree with their parents. These assignments describe periodic models. The XYZ files are finite crops with occupancies and thermal amplitude recorded separately. The finite composition can differ from the bulk even when every site has occupancy one.

## Missing fields and limits

The six catalog rows record “unrotated” with empty orientation fields. A zone axis and structure prototype are absent from the simulation catalog. The lattice scan and source matrix place the legacy beam line along [001] (unsigned, in the legacy basis) in these five specimens. For the distorted cases this is a statement about the simulated geometry. The HDF5s supply native scalar values without absolute intensity unit attributes. dataProbe is a per-stack 256 × 256 plane with no depth index. Row indexes qx, column indexes qy, and row increases downward in the viewer. All probes and reciprocal axes are included. CIFs describe the parent. No images, labels or predictions were regenerated.

Cases 01 and 05 share specimen 1a3e904f-1530-4acd-b5f2-c7e0669eeb69. Their simulations are 229aced2-1551-4987-9480-f6e01fe7d7f9 and 10321242-1664-41ee-9f13-36f15c8ef69f. Both thickness and semiangle change. Across these six deliberately selected examples there are 5 leakage families and five specimens. The pooled numbers describe the six frames, with no population uncertainty estimate.

## Distant errors

At r ≥ 96 px (|q| ≥ 1.92 Å⁻¹), 500 of 1102 false positives (45.4%) and 593 of 987 misses (60.1%) occur outside the radius. This region contains 11.5% of A7 strength and 6.6% of off-beam CBED intensity. An aperture there would also exclude 506 of 1838 true positives. High-angle positions can constrain lattice measurements. The six frames do not establish a universal cutoff or assign a physical origin to an A7 disagreement.

Radial bands use [lo, hi) and include corners. Assignments use saved ranks and reference ordinals, with inclusive 2 px matching over the entire detector before binning. TP and FN use the reference position and FP the refined prediction. FP density uses geometric_mask (beam and border cuts). Measured intensity uses detector pixels at r > disk_radius_px(alpha) + 1, including border pixels. Strength shares use all A7 I_G. Each missed_fraction_of_total_I_G uses the whole-frame or pooled strength denominator. Empty denominators give blank entries. Tail columns count r ≥ lo. The combined row group pools numerators and denominators across frames.

## Files and reproduction

Open [E1_CBED_Crystal_Review.html](E1_CBED_Crystal_Review.html) locally. spots.csv has one row per TP, FP or FN, with zero-based candidate rank and reference ordinal, raw logit, its sigmoid, I_G, z, weak flag and decode-stage miss reason where applicable. Empty endpoints are null. The NPZ files use the same ledger order and preserve both endpoints. Rejected overlays use candidates with 4 ≤ z < 7 and never enter the ledger.

Run from the project root at d7bcd91ea128ffbcc87365198637ad356596e1e6. The script loads both YAMLs and honors their configured data and run roots. The spotiflow interpreter uses the installed adjacent abTEM crystallography libraries for the legacy parent pickles. scripts/ and tests/ in the ZIP contain the audit sources. checks.json records their hashes, inputs, run environment, case measurements, known spots and pixels, and browser results. SHA256SUMS covers the bundle.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /pscratch/sd/i/iman/0_conda/spotiflow/bin/python scripts/export_e1_six_frame_review.py
```

Offline browser verification: PASS · local WebKitGTK: six frames, four pixel values and TP marker positions per frame, FP/FN/rejected toggles, contrast/reset, full/weak/corner crops, cursor, radial counts and shares.

The trial radius, exposure, marker switches and crop affect display and diagnostics only.

## Per-frame source and cell details

| Case | Full frame ID | Family | Catalog row | Depth | HDF5 path from data root |
|---|---|---|---:|---:|---|
| 01 | 1a3e904f-1530-4acd-b5f2-c7e0669eeb69/229aced2-1551-4987-9480-f6e01fe7d7f9/t02 | fam-de4f56bb7b23 | 300 | 2 | 1a3e904f-1530-4acd-b5f2-c7e0669eeb69/229aced2-1551-4987-9480-f6e01fe7d7f9_training.h5 |
| 02 | 0853fce4-8ea1-4738-870d-0359b275db55/3ec19ab3-5f6d-44ee-87f5-0c2650d3a3e1/t03 | fam-b0f7af6fe6e9 | 85 | 3 | 0853fce4-8ea1-4738-870d-0359b275db55/3ec19ab3-5f6d-44ee-87f5-0c2650d3a3e1_training.h5 |
| 03 | 1e57c765-36bb-4e94-b251-d65ffe6bd697/a390ab41-6adb-4ff5-b425-d3e13d01bfd2/t18 | fam-1cc52be0a2a9 | 350 | 18 | 1e57c765-36bb-4e94-b251-d65ffe6bd697/a390ab41-6adb-4ff5-b425-d3e13d01bfd2_training.h5 |
| 04 | 999c4d1a-269c-4149-bbcc-53b6093d9e5b/502cd13c-b490-41f3-a0e7-7d5aa84cdff2/t15 | fam-4c9fd3d0f456 | 1812 | 15 | 999c4d1a-269c-4149-bbcc-53b6093d9e5b/502cd13c-b490-41f3-a0e7-7d5aa84cdff2_training.h5 |
| 05 | 1a3e904f-1530-4acd-b5f2-c7e0669eeb69/10321242-1664-41ee-9f13-36f15c8ef69f/t20 | fam-de4f56bb7b23 | 301 | 20 | 1a3e904f-1530-4acd-b5f2-c7e0669eeb69/10321242-1664-41ee-9f13-36f15c8ef69f_training.h5 |
| 06 | 7cd61186-a414-49e3-98c4-4fad3fc9cffe/a2f1f88f-934a-4ec4-827c-f2e964d714bd/t02 | fam-7d2e28b950fb | 1478 | 2 | 7cd61186-a414-49e3-98c4-4fad3fc9cffe/a2f1f88f-934a-4ec4-827c-f2e964d714bd_training.h5 |

| Case | Conventional a, b, c (Å) | α, β, γ (°) | Centering | Reduced ratio | Occupied simulation atoms, by element | Original XYZ from data root |
|---|---|---|---|---|---|---|
| 01 | 27.86485, 5.37174, 14.06431 | 90.0000, 91.3064, 90.0000 | C | Na3GdP2O8 | Na 21569, Gd 7056, P 14204, O 56733 | unrotated/181/1a3e904f-1530-4acd-b5f2-c7e0669eeb69.xyz |
| 02 | 11.98273, 19.53390, 3.49357 | 90.0000, 90.0000, 90.0000 | P | Ta11Si2Se8 | Ta 33404, Si 6076, Se 23660 | unrotated/117/0853fce4-8ea1-4738-870d-0359b275db55.xyz |
| 03 | 3.59556, 3.59556, 5.45444 | 90.0000, 90.0000, 90.0000 | P | FeS | Fe 36064, S 35868 | unrotated/124/1e57c765-36bb-4e94-b251-d65ffe6bd697.xyz |
| 04 | 6.68390, 6.89056, 8.55535 | 90.0000, 90.0000, 90.0000 | P | SO5 | S 13162, O 63180 | unrotated/7/999c4d1a-269c-4149-bbcc-53b6093d9e5b.xyz |
| 05 | 27.86485, 5.37174, 14.06431 | 90.0000, 91.3064, 90.0000 | C | Na3GdP2O8 | Na 21569, Gd 7056, P 14204, O 56733 | unrotated/181/1a3e904f-1530-4acd-b5f2-c7e0669eeb69.xyz |
| 06 | 5.44818, 5.44818, 4.70316 | 90.0000, 90.0000, 120.0000 | P | Ta3C | Ta 61692, C 20564 | unrotated/136/7cd61186-a414-49e3-98c4-4fad3fc9cffe.xyz |

The full-frame ID consists of specimen UUID / simulation ID / depth tag. All frames used 300 kV, 0.02 Å⁻¹ per pixel and the unrotated recipe. Divide thickness in Å by ten for nm. The XYZ site counts include the finite crop; for example, the SO5 parent has 16.67 at.% S and its simulation box has 17.24 at.% S.
