# Rotated Bragg diffraction dataset audit

**2026-12-27 UTC · Spotiflow · read-only CPU inspection**

## Decision summary

**The frozen family split can be reused. The current loader cannot be pointed directly at this tree.** The root mixes three kinds of data, lacks a master simulation table and contains incomplete angle groups. Use the orientation UUID to find the three stacks and the original parent’s family to decide access.

| Question | Finding |
|---|---|
| How much new coverage is there? | 9,998 rotated UUIDs from all 1,000 original source rows, 990 material IDs and 950 leakage families. No new family. |
| Which rotations? | 5,000 nominal low-index zone views and 4,998 free three-angle views. Their physical distinctness and exact transforms are unverified. |
| Does every group support A8? | **No.** 9,978 rotated UUIDs have all three files. 20 lack one angle. Another 103 directories are labeled `unrotated`. |
| What is available for development? | **7,829 complete train + validation orientations**, nominally 195,725 A8 triplets and 587,175 angle-specific frames. Apply the inner training split for a Round 5/6 comparison. |
| What is the main scientific risk? | The legacy unrotated structures have known lattice errors. The rotated tree lacks the structures needed to verify the actual beam directions. Treat zone axes as requested metadata. |
| What should be budgeted? | About 154 GB of input cache and 25 GB of A8 products for development, plus A7, manifests and headroom. A provisional budget is 250 GB of new scratch space and 1.5–3 h on a CPU node at prior concurrency. |

**Evidence levels.** Counts of directories, filenames, bytes, sidecar rows and joins are census results. HDF5 internals and signal checks are **sampled**. All rotated frame and triplet totals are **nominal** products of file counts and 25 depths. They are upper bounds on usable data under the expected schema. No full rotated integrity scan or labeling run was performed.

## 1. Roots, organization and size

The following aliases are local paths. `U` is the legacy data root in `configs/experiment.yaml`. The comparison excludes separate abTEM datasets, zip archives and everything outside the two named roots.

```text
B   /pscratch/sd/i/iman/1_datasets/simulated_Bragg
R   /pscratch/sd/i/iman/1_datasets/simulated_Bragg/rotated_data/ml-ai-4dstem-main-rotated
U   /pscratch/sd/i/iman/1_datasets/simulated_Bragg/unrotated_data/ml-ai-4dstem-main-unrotated
V   B/dinov3_explora_physical_views_v2
P   /pscratch/sd/i/iman/5_4DSTEM
S   P/20_spotiflow
W   P/20_spotiflow_runs
D17 P/17_DINOexplora
D19 P/19_DINOexploraNewDataset
```

| Verified inventory | U | R, entire requested root |
|---|---:|---:|
| UUID directories with a `simulation_dataframe.pkl` | 1,000 | 10,101 |
| `*_training.h5` stacks | 3,000 | 30,282 |
| HDF5 logical bytes | 59,800,008,000 | 603,621,280,752 |
| All regular file bytes | 66,184,328,095 | 603,659,168,729 |
| Total size in GiB | 61.64 | 562.20 |
| Local XYZ structure files | 1,000 | 0 |
| Frames at 25 depths per stack | 75,000, prior audit passed | 757,050 nominal, includes unrotated files |

Both trees use `<uuid>/<sim_id>_training.h5`. Each stack is **19,933,336 bytes** by file stat. A stack is one orientation and one probe convergence semiangle. The depth axis supplies the individual diffraction patterns. The filename encodes neither the angle nor the depth. The suffix `_training` conveys no split assignment.

- **U** has `master_simulation.pkl` (3,000 × 47), `unrotated_rotation_dataframe.pkl` (1,000 × 32) and **`1625776961_master_rotation_dataframe.pkl`** (11,425 × 32, the cross-tree orientation catalog). `U/unrotated/0` through `199` hold the XYZ files, with ten larger generation pickles under `U/unrotated/`. Other root entries include notebooks, batch scripts, logs, `training_parq/` and Dask locks. All 3,000 stack paths match the saved Spotiflow audit. All 1,000 cataloged XYZ paths resolve after replacing `/data/` with `U/`.
- **R** contains the UUID directories and `dask-worker-space/{global.lock,purge.lock}`, both locks empty. The only files in UUID directories are 10,101 pandas pickle sidecars (37,887,977 bytes total) and the HDF5 stacks. No root catalog, XYZ tree or split file was found. Exclude the sibling `B/rotated_data/rotate/` from enumeration.
- **Path translation.** Read the sidecar index as `sim_id`, convert UUID and path objects to strings and check `filenameOutput = /data/<uuid>/<sim_id>_prismatic.h5`. Resolve the measured file as `R/<uuid>/<sim_id>_training.h5`. All 30,303 sidecar rows obey the index/path rule. `structure_save_name` is a historical path such as `/data/zone/191/<uuid>.xyz`, unavailable in R. The rotated master rows and local sidecars agree on identity and orientation fields. Ignore the differing placeholder `name`.

### Representative paths

```text
R/0003bd29-4cff-4172-88d5-ac7b61aab08c/simulation_dataframe.pkl
R/0003bd29-4cff-4172-88d5-ac7b61aab08c/7c7aea6e-2149-45ec-8cf0-86f095100e3d_training.h5
R/000675f8-59ef-4a57-94ec-a72059d9bc8d/f414963b-535a-4721-8494-1e69e4e823c9_training.h5
U/875a7c1d-4744-47f4-90e6-318bb2660546/89ee9413-d641-4e07-a6b8-31d92a133210_training.h5
U/unrotated/10/875a7c1d-4744-47f4-90e6-318bb2660546.xyz
```

## 2. Reconciliation and A8 coverage

Every R sidecar has three rows and exactly `probeSemiangle = {1,2,4}` mrad. The following counts use the **actual files** matched to those rows. A complete UUID has three distinct simulation IDs with all three files present. No extra, unexpected or repeated simulation filenames were found within R.

| Sidecar type | UUIDs | 1 mrad | 2 mrad | 4 mrad | Stacks | Nominal frames | Complete UUIDs | Nominal complete triplets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zone` | 5,000 | 4,996 | 4,997 | 4,996 | 14,989 | 374,725 | 4,989 | 124,725 |
| `free` | 4,998 | 4,996 | 4,995 | 4,994 | 14,985 | 374,625 | 4,989 | 124,725 |
| **Rotated only** | **9,998** | **9,992** | **9,992** | **9,990** | **29,974** | **749,350** | **9,978** | **249,450** |
| `unrotated` in R | 103 | 103 | 103 | 102 | 308 | 7,700 | 102 | 2,550 |
| All R | 10,101 | 10,095 | 10,095 | 10,092 | 30,282 | 757,050 | 10,080 | 252,000 |
| U baseline | 1,000 | 1,000 | 1,000 | 1,000 | 3,000 | 75,000 | 1,000 | 25,000 |

**What accounts for the gap?** The published design specifies five low-index and five random orientations per crystal, 25 depths and three semiangles, giving 750,000 patterns. [Munshi et al., Methods, *Disentangling multiple scattering with deep learning*](https://www.nature.com/articles/s41524-022-00939-9). The local evidence resolves the difference as follows.

1. The master catalog has 1,000 unrotated, 5,425 zone and 5,000 free UUIDs. **427 rotated catalog UUIDs have no directory.** For 85 parents, each of five absent zone UUIDs has a present counterpart with identical `row_id`, `loop_count`, `rotation_seed` and `uvw`. These 425 redundant catalog descriptions add no missing zone choices. Their origin is unknown.
2. Two free choices genuinely lack directories. They are `caac38e4-1b0f-4095-a037-d062e02bb38e` (row 351, `mp-1176640`, loop 4) and `efd82c08-2b17-472e-b9a1-7d6e6ffb306d` (row 997, `mp-1113508`, loop 1). This removes six expected stacks. The remaining 998 parents have ten rotated directories each.
3. **20 rotated directories have two stacks each**, missing six 1 mrad, six 2 mrad and eight 4 mrad files. This removes another 20 stacks. Thus `750,000 − (6 + 20) × 25 = 749,350` available nominal patterns. Rejecting the remaining 40 unmatched stacks leaves **748,350 angle-specific frames** in complete groups. 978 parents retain ten complete views and 22 retain nine. Appendix A lists every partial directory.
4. **103 extra unrotated directories** explain the higher raw file count. Three share UUIDs, nine simulation IDs and equal sidecar tables with U. The other 100 are absent from the master rotation catalog and cover `row_id` 100–199 once each. Their material identities and rotation seeds match the corresponding unrotated parents. One is partial. Exclude all 103 from rotated experiments, including the 99 complete ones with new UUIDs.

### Which crystals and families are represented?

Both U and the complete rotated subset cover **1,000 source records**, **990 distinct `mat_id` values**, **950 pretty formulas**, **950 reduced compositions**, **950 leakage families**, 133 catalog space-group numbers and seven crystal systems. Ten material IDs occur twice. The number of physically distinct simulated structures cannot be inferred from UUIDs alone. Here “family” means the frozen Spotiflow leakage group. Crystal systems below are the catalog classifications of the parent structures.

| Crystal system | Parent UUIDs | Families touching system | Zone UUIDs present | Free UUIDs present | Complete rotated UUIDs |
|---|---:|---:|---:|---:|---:|
| Cubic | 174 | 173 | 870 | 869 | 1,738 |
| Hexagonal | 98 | 97 | 490 | 490 | 978 |
| Monoclinic | 162 | 156 | 810 | 810 | 1,616 |
| Orthorhombic | 222 | 216 | 1,110 | 1,109 | 2,215 |
| Tetragonal | 139 | 137 | 695 | 695 | 1,388 |
| Triclinic | 78 | 70 | 390 | 390 | 778 |
| Trigonal | 127 | 118 | 635 | 635 | 1,265 |
| **Distinct total** | **1,000** | **950** | **5,000** | **4,998** | **9,978** |

Family counts by system overlap. Fourteen families span two systems and one spans four. Family sizes are 915 singletons, 26 pairs, five triples, three groups of four and one of six parent UUIDs.

## 3. What “rotated” means

**The evidence supports a mixture of requested zone axes and random three-angle specimen orientations.** It does not establish a separate population of detector-plane image rotations or controlled small tilts around identified zones. There is no measured tilt-to-nearest-zone field. Neither rotation class provides a full legacy rotation matrix, and the HDF5 coordinates describe the detector grid.

### Zone views

All 5,000 present `zone` UUIDs store integer `uvw` equal to `[u,v,w]`. Every parent has five different raw triplets. All 26 nonzero triples from `{0,1,2}³` occur. The histogram includes the 11 partial zone UUIDs. Each cell is `[uvw] count`.

| u = 0 | u = 1 | u = 2 |
|---|---|---|
| — | [100] 184 | [200] 197 |
| [001] 169 | [101] 194 | [201] 174 |
| [002] 211 | [102] 196 | [202] 191 |
| [010] 198 | [110] 171 | [210] 175 |
| [011] 188 | [111] 205 | [211] 188 |
| [012] 192 | [112] 187 | [212] 201 |
| [020] 172 | [120] 187 | [220] 199 |
| [021] 211 | [121] 210 | [221] 192 |
| [022] 201 | [122] 199 | [222] 208 |

A seed replay reproduced **5,000/5,000** choices. With the 26 triples in ascending lexicographic order, use `np.random.RandomState(int(rotation_seed)).choice(26, 5, replace=False)` and take the index at `loop_count` (0–4). This establishes sampling of the stored labels.

Dividing each triple by its greatest common divisor leaves **19 direction labels** and **4,773 distinct (source row, reduced direction) pairs**. Of 1,000 parents, 778 have five reduced directions, 217 have four and five have three. The 4,989 complete zone views have 4,767 such pairs. For example, [110] and [220] are parallel. The [001]/[002] entries alone account for 380 UUIDs on 348 parents. Whether these coincide with the unrotated beam depends on the actual lattice and construction. No symmetry reduction, roll equivalence or pixel identity is implied.

### Free views

All 4,998 present `free` UUIDs have a recorded `seed` and `angles = [theta_1, phi, theta_2]`. Their `uvw` fields are empty. No angle component is exactly zero. There are **4,948 distinct numerical triples** (4,939 among complete UUIDs). For each of the ten repeated material IDs, the two parent records share the same five free triples and five zone labels. Counting unique `(mat_id, type, raw parameters)` gives 9,898 present and 9,878 complete nominal choices before reducing collinear indices.

| Parameter, degree scale | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|
| `theta_1` | −179.994 | −91.261 | −1.158 | 90.998 | 179.965 |
| `phi` | −57.272 | −28.791 | 0.128 | 28.848 | 57.284 |
| `theta_2` | −179.977 | −91.506 | −4.821 | 85.203 | 179.699 |

For `abs(phi)` the bins [0,5), [5,15), [15,30), [30,45) and [45,60) contain 429, 826, 1,345, 1,310 and 1,088 UUIDs respectively. These are parameter bins. Calling the first 429 “within 5° of a zone” would require a verified beam transform.

**Evidence for units and random sampling.** For every free catalog row, including the two absent ones, the following calculation recovered the stored triple to at most `2.85e-14` per component. The first and last parameters span ±180°. The middle spans the degree equivalent of ±1 radian. This is strong evidence for the numeric convention. The metadata does not specify Euler sequence, axes, active/passive convention or the transform actually applied. A uniform distribution on SO(3) is unproven.

```python
draws = np.random.RandomState(int(seed)).uniform(-1.0, 1.0, (3, 5))
angles = draws[:, int(loop_count)] * np.array([180.0, 180.0 / np.pi, 180.0])
```

### Limits on physical interpretation

- The earlier `P/18_GenerateData/lattice_audit/README.md` and `lattice_audit.csv` document a transposed lattice in the **unrotated** legacy builder. They flag 654 distorted parents and 482 changes of crystal system. **6,522 complete rotated UUIDs trace to the 654 flagged parent records.** This is a provenance flag. Whether the rotated builder shares the error is unknown. Claims about physical zone accuracy, off-zone distances or symmetry require the original rotated structures or verified generator.
- `D19/src/dinoexplora_pilot/v2/orient.py` builds a **corrected** orientation by taking the real-space direction `[u v w] M` to +z. `D19/reports/v2/stage_03/bulk/bulk_pools.csv` contains 41 zone UUIDs from 21 families, all matched to complete R groups and Spotiflow train. The corresponding `V/structures/v2-orient-v1/<parent>/<child>.json` can provide `facts.rotation` and lattice rows. For example, child `113df488-ebf7-4f3c-acb9-9ce209456e59` has a 3×3 matrix there. These are reconstruction records for a separate simulation. Do not assign those matrices or derived angles to the legacy HDF5 data.

## 4. Metadata and representative records

The per-UUID table has 47 columns. It combines the 32 orientation-catalog columns with 15 simulation fields. The catalog carries `row_id`, `mat_id`, `uuid`, formula, atomic numbers, space group number/symbol/system, density, query time, generator versions, filenames, cell size, type, seeds, loop and orientation fields. **There is no explicit parent UUID in these tables**. Parent and family below are joins described in Section 6.

| Field | Free example | Zone example |
|---|---|---|
| Orientation UUID | `0003bd29-4cff-4172-88d5-ac7b61aab08c` | `000675f8-59ef-4a57-94ec-a72059d9bc8d` |
| `row_id` and material | 51 · `mp-1186898` · RbYb | 958 · `mp-554159` · Li2BeSiO4 |
| Catalog symmetry | hexagonal, 187, `P-6m2` | orthorhombic, 20, `C222_1` |
| Parent UUID | `875a7c1d-4744-47f4-90e6-318bb2660546` | `a26678aa-7efe-4db0-9825-739ed0e0692e` |
| Family and split | `fam-adb1fec9930b` · train, detector | `fam-e9b835702d4e` · train, detector |
| Type, loop, seed | `free`, 4, `seed=9548386` | `zone`, 3, `rotation_seed=73817505` |
| Orientation | [136.779217, −46.057320, −124.806385] | [2, 0, 1] |
| Structure path prefix | `/data/free/10/` | `/data/zone/191/` |

| Record | Semiangle (mrad) | `sim_id` from sidecar index | `simulation_seed` |
|---|---:|---|---:|
| Free | 1 | `7c7aea6e-2149-45ec-8cf0-86f095100e3d` | 23276348 |
| Free | 2 | `9012accb-fc6a-4a19-9745-1a022eba9a87` | 73773667 |
| Free | 4 | `3fb20ba5-ed3d-4c55-9e35-cfaa97b85cdd` | 25301810 |
| Zone | 1 | `f414963b-535a-4721-8494-1e69e4e823c9` | 5497809 |
| Zone | 2 | `9fb7466f-35a6-4ea3-b27c-2a99defcf500` | 52305848 |
| Zone | 4 | `e57505ad-d566-4d90-87d2-fc86ac1a5d16` | 87259626 |

**Nominal settings checked across all 30,303 R rows and 3,000 U master rows.** Both use `pyprismatic`, `multislice`, `E0=300` (300 kV accelerating voltage), `probeDefocus=0`, `numFP=1`, `sliceThickness=2` Å, `numSlices=10`, `potBound=2` Å, `no_pixels=[512,512]` and `realspacePixelSizeX/Y=0.09765625` Å. The simulation cell is [50,50,500] Å. `alphaBeamMax` is 2, 4 or 8 for `probeSemiangle` 1, 2 or 4 mrad respectively. Use the latter for A8. The 512 grid is the simulation grid. Three values of `simulation_seed` each occur twice within the rotated sidecar rows. Seeds are unsuitable as identity keys.

## 5. HDF5 evidence and detector conventions

**Sampling.** Within complete detector-training UUIDs, sort UUIDs lexicographically and take the first per (catalog system, rotation type). Add the two RbYb zone siblings below. Read all three headers, coordinates, depths and probes per orientation, plus the unrotated RbYb triplet. **48 rotated and three U files** all had the same eight contiguous, uncompressed datasets, empty root/dataset attributes, unlabeled dimensions and exactly equal coordinate and depth arrays.

| HDF5 key | Shape | Type | Interpretation or observed range |
|---|---|---|---|
| `dataMeas` | (256, 256, 25) | float32 | CBED intensity on the vacuum-probe peak scale. Values can exceed 1. |
| `dataPots` | (256, 256, 25) | float32 | Nonnegative potential-derived reciprocal-space magnitude map for A8, in stored units. |
| `dataProbe` | (256, 256) | float32 | Vacuum probe diffraction intensity per stack, [0,1] in sample. |
| `dataQz` | (256, 256, 25) | float32 | Signed weighted qz mean, approximately −0.08322 to +0.08322 in the full rotated sample. Unused by A8. |
| `qx` | (256, 1, 1) | float64 | Axis 0, rows, −2.56 through +2.54 Å⁻¹ in steps of 0.02. |
| `qy` | (1, 256, 1) | float64 | Axis 1, columns, same range and spacing. |
| `qz` | (1, 1, 250) | float64 | Unshifted FFT order, 0 through +0.248 then −0.250 through −0.002 Å⁻¹, step 0.002. |
| `thicknesses` | (25,) | int64 | 20, 40, …, 500 Å (2–50 nm). Zero-based `t=0…24` gives `20 × (t+1)` Å. |

Use `dataMeas[:, :, t]` and `dataPots[:, :, t]` directly, with zero scattering at **(row 128, column 128)**. Never use the 250-element `qz` axis as the depth index. `S/src/bragg_spotiflow/inputs.py` moves depth first for the model without transposing the detector. The coordinate conventions agree with `P/18_GenerateData/4D-MAKE_abTEM_integration_plan.md` and `4D-MAKE-abTEM/training_utils.py`. These sources support the normalization and interpretation of `dataPots` as a windowed, qz-filtered Fourier magnitude projection. The original 4D-PREP converter was not independently verified for R. No additional camera length, pixel pitch, detector roll or physical dose calibration was found in the sampled files.

**Full-array checks.** Read all depths of 12 rotated stacks (the two records above plus RbYb [110] `cd9b1aa8-8029-48ba-962d-f078f6c9b801` and [220] `e3bdf2f6-4f72-4c5f-8611-28c9e1963c46`) and three U parent stacks (row 51). Ranges below are rounded extrema over all pixels and depths of the stated stacks.

| Specimen | mrad | `dataMeas` min … max | `dataPots` min … max |
|---|---:|---:|---:|
| RbYb free | 1 | 4.320e−12 … 0.98439 | 0.05746 … 3110.20 |
| RbYb free | 2 | 8.474e−12 … 1.00282 | 0.05021 … 3108.06 |
| RbYb free | 4 | 3.319e−11 … 1.02001 | 0.03949 … 3108.28 |
| Li2BeSiO4 [201] | 1 | 7.574e−13 … 0.99367 | 0.01868 … 5350.22 |
| Li2BeSiO4 [201] | 2 | 1.211e−12 … 0.99747 | 0.01789 … 5351.74 |
| Li2BeSiO4 [201] | 4 | 3.333e−11 … 1.42954 | 0.02174 … 5348.20 |
| RbYb [110] and [220] | all | 7.516e−13 … 1.22820 | 0.03492 … 3399.94 |
| RbYb unrotated | all | 7.410e−12 … 1.11104 | 0.03385 … 3311.13 |

- All 375 measured planes had distinct 8-byte BLAKE2b digests in this sample. All sampled full arrays were finite, measurements and potentials were nonnegative, and every potential plane had a maximum at the center. No corpus-wide pixel-duplicate, corruption or clipping conclusion follows.
- At each angle the 17 sampled probes had the same digest. Sums at 1/2/4 mrad were 18.3512, 75.1756 and 311.8670. Maximum radii above half the peak were 2.236, 4.472 and 9.899 px. The A7/A8 beam exclusions include a margin and are about 3.540, 6.079 and 11.159 px.
- In the four fully sampled rotated groups, pixelwise Pearson correlations of matched-depth `dataPots` between angle pairs ranged from 0.972 to 0.997 (300 comparisons). At 1 mrad and 200 Å, the parallel [110]/[220] pair had correlation 0.9889 and different arrays. Correlation, especially with a strong central peak, cannot prove registration or independent views.

## 6. Linking parents and preserving splits

**Use the frozen parent family as the unit of independence.** The following join was checked on the snapshot.

1. Use `U/1625776961_master_rotation_dataframe.pkl` keyed by string `uuid`. Take `zone` and `free` rows that have a matching R directory and verify against the local sidecar. Use `row_id` as a column, never the DataFrame index.
2. Join the child’s `row_id` to the unique `unrotated` row of that catalog. All integers 0–999 occur exactly once on the parent side. Validate the inferred parent against `U/master_simulation.pkl` and `U/unrotated_rotation_dataframe.pkl`. All 10,425 rotated catalog rows agree with the mapped parent on `mat_id`, query time, formula, atomic numbers and space-group fields. This join is specific to these catalog versions.
3. Cross-check `V/registry/entities_v2-cohort-v1.csv`, matching child `uuid` to `entity`, `kind=orientation`. Its `parent_uuid` is a semicolon-separated candidate list derived by `mat_id` in `D19/src/dinoexplora_pilot/v2/cohort.py`. The row-based parent is always in that list. **200 present orientations have two candidate parents.** In each case the two candidates share a family. Example child `00225aa4-ce3c-4ad2-b2f8-fce8bd9d5c3f` has `mp-1223855` and row 934, identifying `59756cfc-6a52-4776-ae3c-01305e900585` over the row 12 alternative. Both belong to `fam-51ca83e4f7dc`. Avoid a many-to-many material join.
4. Map parent `uuid` to `family_id` and `split` from **`W/sf-bragg-v2/audit/families.csv`**. These assignments agree with `W/sf-bragg-v2/manifest/frames.parquet` for all 1,000 parents and with every child’s registry family. The registry marks orientations `eligible=False` for its own specimen selection. That flag is independent of file completeness.
5. Preserve the `D17/outputs/manifest/v1/frames.parquet` formula-grouped, system-stratified split (seed 0), with Spotiflow’s `val → validation` rename and **whole-family withholding** from `V/splits/v2-cohort-v2_roles.csv`. The D17 prior labels and V2 roles matched the saved family table for all parents. Of the original 95 validation and 190 test families, 13 and 29 respectively move to withheld. V2 calls the 42 reserved families `fresh_validation` (14) and `fresh_test` (28).

Spotiflow’s `src/bragg_spotiflow/data.py` links formula, material ID, reduced composition, structure digest, parent and alias relationships, including the V2 registry. Recomputing the family hash from each sorted list of **unrotated parent UUIDs** reproduced all 950 IDs. Adding child IDs to that hash would change it. No parent, family, material ID, formula or reduced composition in the complete rotated cohort spans splits. This check addresses metadata leakage. It does not exclude repeated images under different identities.

| Frozen split | Families | Parents | U frames | Complete zone | Complete free | Partial | Complete total | A8 triplets | Rotated frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 665 | 698 | 52,350 | 3,479 | 3,482 | 18 | 6,961 | 174,025 | 522,075 |
| Validation | 82 | 87 | 6,525 | 435 | 433 | 1 | 868 | 21,700 | 65,100 |
| Test, locked | 161 | 172 | 12,900 | 860 | 859 | 1 | 1,719 | 42,975 | 128,925 |
| Withheld, closed | 42 | 43 | 3,225 | 215 | 215 | 0 | 430 | 10,750 | 32,250 |
| **Total** | **950** | **1,000** | **75,000** | **4,989** | **4,989** | **20** | **9,978** | **249,450** | **748,350** |

- **Round 5/6 comparison.** `W/sf-bragg-round5/inner_split.csv` and the Round 6 counterpart are byte-identical. The detector subset maps to 598 families, 629 parents, 6,271 complete orientations and 470,325 frames. The head subset maps to 67 families, 69 parents, 690 orientations and 51,750 frames. Preserve these roles when comparing to that baseline.
- **Prior exposure.** D17 and Spotiflow have previously evaluated test families. The D19 Stage 3 `training_expansion` pool also contains five Spotiflow test and three validation families. The split remains internally consistent for Spotiflow. Check provenance of any transferred weights before calling the evaluation independent. Hold the test split until a new protocol lock and keep all withheld descendants closed.

## 7. A8 compatibility and outstanding checks

The data layout supports the **A8 rule** in the sampled groups. A8 uses one `dataPots` plane per semiangle, ordered 1, 2, 4 mrad, at the same orientation and depth. It averages in float64 and casts to float32. Shared peaks use `z ≥ 5` and the prominence rule. Unresolved sites and per-angle beam/geometry masks are handled separately. The model input is the corresponding single `dataMeas` frame. `dataProbe` is useful for calibration checks.

**The existing run is pinned to U.** `configs/experiment.yaml` and `data.py::read_catalog` expect a master table and `rotation_type=unrotated`. `configs/a8.yaml` pins the prior manifest and split. `a8/cohort.py::group_triplets` checks recipe, angles, simulation IDs, thickness, family and split for each `(uuid, depth_index)`. `read_specimen` and `triplet_planes` check coordinates, depths, plane validity and digests. A root substitution alone would fail. Keep existing records and caches frozen.

The following checks belong to a future, separately authorized run.

- Keep `uuid` equal to the **child orientation UUID** for frame and A8 grouping. Carry `parent_uuid`, `row_id`, `family_id`, split, rotation parameters, `sim_id`, semiangle, depth and dataset version separately. Keep the `<child>/<sim_id>/tNN` frame identity within a new dataset namespace. Never pool angles across siblings, approximate missing planes or use a two-angle mean.
- Use a distinct manifest, recipe accepting the two verified types, split record and cache location. Confirm all eligible stacks have the sampled shape, dtype, q-grid, probe/angle association, thickness sequence and finite signals. Verify nonnegative potentials, record empty planes, compare measured-plane digests across siblings and against U, and flag near-duplicates. Check the training-only intensity distribution against the existing log window (`offset=7.55e−5`, `ceiling=2.02`). Avoid tuning on test or withheld data.
- First evaluate technical compatibility on a small detector-training subset spanning both rotation types, multiple systems, parallel directions and thin/thick specimens. Require exact three-way alignment and successful A8 input checks, and inspect overlay registration and clipping before scaling. For later comparisons, separate zone/free results, keep a fixed unrotated baseline and resample whole families for uncertainty. More views do not increase the independent family count.

**Duplicate checks.** The three U UUIDs also present in R are `0a0854e9-9ef4-4245-a91c-17f6c9ea1d96`, `0a2b6915-f858-4fa4-9fd7-5f35df72adb6` and `0a72d23f-e9e1-4358-92b6-af1ffe9d3b56`. All three stacks of the first training UUID compared byte-equal with U. No true rotated simulation ID collided with U. The sibling `B/rotated_data/rotate/00e41af1-b8e9-46cc-b637-0a4de8813dc6/` duplicates the same R child, with byte-identical sidecar and three stacks. Avoid recursively merging both trees. Other possible content duplicates remain untested.

## 8. CPU and scratch estimates

**Scope.** Preprocessing only, using the existing one-channel float32 input, A7 comparison cache and A8 per-orientation products plus flat training cache. GB are decimal. Inputs cost `256 × 256 × 4 = 262,144` bytes per frame before small headers. One packed ignore mask costs 8,192 bytes per frame. The A8 products below include per-orientation and flat copies of masks. Test and withheld numbers are capacity scenarios only.

| Complete rotated scope | Orientations | HDF5 files, GB | Input payload, GB | A8 products, GB est. | A8 labels + cache, min est. |
|---|---:|---:|---:|---:|---:|
| Train + validation | 7,829 | 468.17 | 153.92 | 25.13 | 22.4 |
| Train + validation + test, after lock | 9,548 | 570.97 | 187.72 | 30.64 | 27.3 |
| All including withheld, arithmetic only | 9,978 | 596.68 | 196.18 | 32.02 | 28.6 |

**Basis and limitations**

- `W/sf-bragg-a8-v1/labels.json` and `profile.json` record job 63829718 on U, 785 train/validation specimens, 19,625 triplets, 64 workers, 116.2 s labeling and 18.67 s building the cache. The worker pool used 6,599.76 busy worker-seconds. The four directories `sites/`, `frames/`, `ignore/` and `training_cache/` total 2,519,354,493 bytes. Multiply by `N/785` for the estimates. Development is 9.97× that scale, about **18.3 busy worker-hours** for labeling. This assumes similar peak density, existing A7 labels, comparable I/O and parallelism.
- `W/sf-bragg-v2/logs/slurm/sfb-audit-63636541.out` and `S/reports/STATUS.md` document the prior 3,000-stack audit plus train/validation inputs and A7 preparation in 5 min 36 s, with ~1.1 GB of A7 labels. Rescaling the logged audit (~49 s) by 23,487/3,000 and preparation (~246 s) by 7,829/785 gives ~47 min, plus ~22 min for A8. Allow **1.5–3 h** at comparable 64-worker concurrency for a future development run, including overhead and variability. No rotated timing was measured.
- **Storage and I/O.** For development, ~154 GB of inputs + ~25 GB A8 + ~11 GB A7 gives ~190 GB before temporary files and metadata. Reserve ~250 GB additional scratch, excluding existing source files, model artifacts and predictions. A full integrity pass reading measurements, potentials and probes, followed by input, A7 and A8 passes, would request ~776 GB of array payload before caching. The contiguous depth-last layout favors reading a stack once per pass.
- **Memory.** One set of three potential stacks is 18.75 MiB. Historical A8 maximum worker RSS was ~760 MB, so 64 such workers suggest ~49 GB before the parent, file cache or shared-page adjustment. A provisional **96–128 GB host memory** budget warrants a pilot measurement. `labels.py::split_labels` aggregates split-wide A7 rows in memory, making peak RSS particularly uncertain. Keep the existing memory-mapped input and A8 arrays. Storage and runtime depend on candidate density and filesystem contention. No GPU is required for this preprocessing estimate.

## Appendix A. Every missing stack under a present UUID

Append `_training.h5` to the missing simulation ID under `R/<uuid>/`. Each absence affects all 25 expected depths. Split indicates the inherited assignment before excluding the incomplete group.

| Directory UUID | Type | Missing mrad | Missing simulation ID | Split |
|---|---|---:|---|---|
| `0a3ea3a0-4733-4506-8c8a-7d790fff328a` | free | 2 | `c9a2a288-2951-4663-adf1-f2cd8a1cf186` | train |
| `0a4e90ae-8008-4869-b742-eb74a59b6935` | free | 4 | `65355ea2-2ced-4be8-937f-5f78e83764cb` | train |
| `0a5355cb-bb62-44aa-9692-3401803ad3a1` | zone | 4 | `ec61b7a6-3d9b-4820-8ed1-d5825b45fd95` | train |
| `1758ba51-12a7-4c27-85bb-3e878c982317` | free | 1 | `3ebe6793-4443-4a60-a7e0-14e182723c8f` | train |
| `1f1e880a-fa5c-49ce-9ec1-7afa89aa1d97` | zone | 2 | `8e609b1b-cdf2-4b18-bd64-3f4e41e14f80` | train |
| `2cf82583-e29b-4b9b-9dff-3c06eed16a05` | zone | 2 | `ff0323e1-b848-4726-b5ac-8162e3bc9947` | train |
| `32714566-051d-4aff-8fc3-63a41f50ba88` | free | 2 | `640ea94b-5bf0-486d-8cd2-bd9587323219` | validation |
| `46af4ebe-939d-4f99-9b1a-6528f7776b4e` | unrotated | 4 | `5b104be3-4b59-4a4b-86dc-0ad681870084` | excluded |
| `4a60f60e-9355-4fed-9063-540f16420bd1` | zone | 2 | `fd216a3a-0289-403e-a3bf-5787cac92a03` | train |
| `5e721a76-83c8-464f-bb4f-5af48c99f41d` | zone | 1 | `5bb0ef81-d9f0-4614-b267-41a1a38371b4` | train |
| `60f49a36-1575-496c-8774-48c6db44b1e4` | zone | 4 | `5ef75fba-a344-4850-bd43-c56319b5ca31` | train |
| `6fb4e068-cef1-425e-a203-429d569e87d5` | zone | 1 | `965c23b3-ccd1-435c-90a5-305565c81fd6` | train |
| `7b11e60d-962d-47f8-ac91-3909720a40ef` | free | 1 | `72c48bfb-30ff-44d9-865c-232ea7baa0da` | test |
| `888b23ea-c67b-42b8-8756-ca2299c82a50` | zone | 1 | `10082baf-8513-47b4-8614-b49520be5191` | train |
| `8a771287-d8bf-4a0e-97d4-4aa39c34dd79` | zone | 4 | `001cc756-488e-4563-97e8-4673c9dac22d` | train |
| `9e1c2b62-855f-4620-8f50-d18b7e050c52` | free | 4 | `9821744e-9578-4e1f-a66e-f2f84eeea500` | train |
| `af020ae2-6003-4add-8a1e-2255eff147a0` | zone | 4 | `103e9135-2e94-45f8-bd21-4626a924b9a2` | train |
| `b03e7d21-1aaf-4708-8fde-b8d1d3559508` | free | 4 | `70bd8a28-e36d-4480-8d61-22587e781cdb` | train |
| `d481f7e1-678a-43ea-808f-69acd62e367d` | zone | 1 | `92b73fbf-82b5-47cd-986b-283acc38b210` | train |
| `e13f331a-548b-4637-9416-408905cbcfc4` | free | 4 | `eaf17b5b-093b-4f3b-b401-ce3443758720` | train |
| `faef822e-25ca-4bad-8650-f3ac7c8e5c96` | free | 2 | `182dd90c-298a-499e-a50d-b78fcfb9aee0` | train |

## Appendix B. Evidence and reproducibility

The inspection used one CPU process at a time on `login29` without a Slurm allocation. The Spotiflow interpreter was Python 3.12.12 with NumPy 2.5.4, pandas 3.1.1 and h5py 3.16.0. GPU visibility was disabled. BLAS, OpenMP and NumExpr thread limits were one. Sampling was deterministic, with no new random split or simulation. The seed checks replayed existing metadata only. All data access was read-only. Test and withheld assignments were joined as metadata only. No test or withheld diffraction arrays were opened.

| Evidence | Snapshot identity |
|---|---|
| S | `8400ceadad4b9982376b527891671455f045c70f`, existing edits to `README.md` and `reports/STATUS.md` and untracked Round 6 files. The core loader and A8 files were unchanged. |
| D19 | `4a55a925acd620bed6f63595e31459ffd07c8a75`, `configs/pilot_v2.yaml` and `src/dinoexplora_pilot/v2/{cohort,orient,dataplan}.py` |
| D17 | No Git revision available. `src/explora4d/{data,manifest}.py` and `outputs/manifest/v1/split.json`, prior assignment digest `84cad9ef89f644bfebfa0062e13c6a162c500b1e5f702f84b6d34eb4c6a382c1` |
| U master rotation catalog SHA-256 | `66c0204b84857cc673c36348740d448be6f5ee8f2636b66a14ea28af5da9f228` |
| U master simulation SHA-256 | `6bc0238abb0cc67f60ffc159cec67a37243754b61e1462edba76c35daed9d691` |
| V entity CSV SHA-256 | `6743e3667a8b5f1d1b2a623c535193deafb3c47b9ea837dd8f7103cd56996ad4` |
| R name/size inventory SHA-256 | `f0f2d82c7381b268cf8e8609f2d286164e48862286c99f78d98137e190615fdc` over UTF-8 `<uuid>/<filename>\t<decimal bytes>\n` in sorted UUID then filename order, including sidecars, excluding locks. This is a listing fingerprint only. |
| Spotiflow logical split and manifest digests | `3ed56ffbf8a9c39068d40dc0566911490405bbe613da09c66751dc03ec2b1437` and `3987edcb76f95f3dcb3720fddda9d51c9f18986cc7b3aacaff49994e10512ad9` from `W/sf-bragg-v2/manifest/split.json` and `S/configs/a8.yaml` |
| Round 5 and 6 inner split file SHA-256 | `51edf7840f614024607d0f01911754699173d2964bd26e4eff603260e837d40b` |

### Independent count check

This exact command ran from S. It uses only directory names, filenames and existing CSVs. It reproduces the split totals independently of the sidecar reads. The 100 UUIDs absent from the registry appear as `unknown` here. Their sidecars establish `unrotated`. This check alone cannot verify angles, file contents or calibration.

```bash
/pscratch/sd/i/iman/0_conda/spotiflow/bin/python -B - <<'PY'
from collections import Counter
from pathlib import Path
import csv

base = Path('/pscratch/sd/i/iman/1_datasets/simulated_Bragg')
root = base / 'rotated_data/ml-ai-4dstem-main-rotated'
with (base / 'dinov3_explora_physical_views_v2/registry/entities_v2-cohort-v1.csv').open() as f:
    entities = {x['entity']: x for x in csv.DictReader(f)}
with Path('../20_spotiflow_runs/sf-bragg-v2/audit/families.csv').open() as f:
    splits = {x['family_id']: x['split'] for x in csv.DictReader(f)}
# Recount from names and the prior registry independently of the simulation tables.
counts, complete = Counter(), Counter()
for folder in root.iterdir():
    if folder.name == 'dask-worker-space':
        continue
    row = entities.get(folder.name)
    kind = row['rotation_type'] if row else 'unknown'
    n = sum(p.name.endswith('_training.h5') for p in folder.iterdir())
    counts[kind, n] += 1
    if kind in ('free', 'zone') and n == 3:
        complete[splits[row['family_id']]] += 1
print(sorted(counts.items()), sorted(complete.items()))
PY
```

## Audit handoff

- **Implementation** — At the S revision above, the sole deliverable is `S/ROTATED_DATASET_AUDIT.md`. No code, data, configuration, caches or existing stage records changed as part of this audit.
- **Static validation** — Census, catalog reconciliation, seed replay and independent split tally completed. Sections 1–4 and 6 and Appendix A record exceptions and counts.
- **Runtime testing** — Read-only CPU checks at the same revision passed on the Section 5 sample. No full rotated array scan, pipeline run, model training or scheduler action.
- **Scientific validation** — Pending. The archive supports the nominal grouping and sampled grid checks. Physical rotation fidelity, corpus-wide label quality and detector performance remain unknown.
- **PI approval** — The 2026-12-27 request covers read-only exploration and this report. No approval for new preprocessing, split changes, jobs or experiments is inferred.

**Next authorized action** — PI review of the exclusion list, family mapping and proposed training-only checks. Further experimental work awaits a separate decision.
