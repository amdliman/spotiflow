# Damaged A8 training cache

> **Repaired and verified on 2026-12-29**, after the PI's approval. Outcome in the next section. The sections after it are the report of the
> incident as it was written before the repair.

## Outcome

- **State before.** It agreed with this report: the 11 recorded hashes of the damaged arrays, 36 frames, no process writing there.
- **Rebuild.** `scripts/repair_a8_training_cache.py`, on one login node CPU in 15 s, outside the study, its launcher and its tests. It read only
  the A8 label tables and masks of training frames, in manifest order. No image, validation, test or withheld file was opened.
- **Checks before the switch, all passed.** The 11 array hashes against both historical records, frame order, shapes, data types, 52,350 frames,
  31,145,433 accepted peaks, 7,485,952 unresolved sites, and the cache verifier of Round 3.
- **Switch.** The damaged folder was kept under a unique name, the verified one took its place, and all checks passed again there. The
  private maintenance log names the backup.
- **`cache.json`** was written new, because its old hash was never recorded. SHA-256: `de6a263b54d115affc6be4f65370292e6f3984dcab67df93c1b7cba4ec3e7bde`.
- **Prevention.** `tests/guard/write_guard.py` stops every write of a test, also in child processes, that would land outside the temporary
  folder of the session. Synthetic caches refuse a folder that holds anything of another origin. The tests cannot reach the real
  scheduler either. `tests/test_write_guard.py` repeats the incident with a sentinel in place of the A8 run.
- **Open, for the PI.** The damaged backup (0.3 MB) can be deleted. Write permission of finished runs is unchanged.

## The incident

**What happened.** On 2026-12-29 between 15:20 and 15:25 PST, test runs of this study overwrote the A8 label cache of the training
split, `<runs>/sf-bragg-a8-v1/training_cache/train`, with 36 synthetic frames. The coding agent caused it with a faulty test helper
and noticed it at 15:26. The original arrays are lost. The labels they were built from are intact. The damaged cache has not
been rebuilt or replaced.

`<runs>` is the folder `20_spotiflow_runs` beside the checkout.

## Root cause

`tests/rotated_helpers.py::tiny_study` builds the settings of a small synthetic study. It took the real settings and replaced the
run folder (`layout`) and the paths in `v2` with temporary ones, but not `a8_root`. That field still named the real A8 run. The
synthetic frames are written by `write_split` (`tests/round3_helpers.py`), which asks `cache_directory(s, "train")`
(`src/bragg_spotiflow/round3/frames.py:92`) for the folder. For the training split this is `s.a8_root / "training_cache" / "train"`.
Nothing in the helper or in `write_split` refuses an existing folder.

The helper of Round 7, `tiny_round7`, replaces `a8_root` correctly. The error was in the new code.

## Affected files

All 12 files of the folder carry the time 2026-12-29 15:25:00. The original hashes are recorded twice, with the same values:
`reports/sf-bragg-a8/visual_review_data/manifest.json` (`run.training_cache.train.sha256`) and
`reports/sf-bragg-round4-short/metadata/data_checks.json` (`label_caches.train.sha256`).

| File | Original SHA-256 | Present SHA-256 |
|---|---|---|
| `angle_index.npy` | `60df5837995cb9de…` | `6db40d4c4c8f3084…` |
| `geometry_bits.npy` | `4f15aaf618fe97e3…` | the same (depends on the angles only) |
| `has_labels.npy` | `487e9224368a095b…` | `b662ef733293e4d8…` |
| `ignore_bits.npy` | `5486483596b91f7c…` | `1a1f385118928e6d…` |
| `peak_offsets.npy` | `145d59170eaf35ff…` | `1e739dec84d666d4…` |
| `peak_rc.npy` | `3a5182d07f2fe558…` | `86dd13fbd7cdb900…` |
| `peak_strength.npy` | `75b16425c49666a8…` | `14a051ec2fa58195…` |
| `peak_z.npy` | `42c87be929270a22…` | `d0bbb777ec5e0f91…` |
| `unresolved_offsets.npy` | `b3396e336824fb81…` | `33c95efac506fc36…` |
| `unresolved_rc.npy` | `be390928c46d86cb…` | `52603c65f3ca4c72…` |
| `unresolved_reason.npy` | `49aa1a34e299f524…` | `aa6afeeb0760fd6e…` |
| `cache.json` | not recorded | replaced |

| Record | Original | Now |
|---|---|---|
| Frames | 52,350 | 36 |
| Accepted peaks | 31,145,433 | 504 |
| Unresolved sites | 7,485,952 | 180 |
| Frame order | `f8382a19bb162c18…` | `52114f6ecadf9eb9…` |
| Bytes | 995,519,996 | about 0.33 million |

**Not affected.** A scan of the whole runs folder, except the shared model cache `cache/spotiflow`, found no other file changed on that
day after 14:00. In the same A8 run, `sites/`, `ignore/`, `frames/`, `tables/`, `labels.json` and `training_cache/validation` keep their
times of 2026-12-24.

## Consequences

- **This study** does not read the cache. It builds its labels from the rotated planes (`rotated/arrays.py`).
- **Finished results** of Rounds 3 to 7 do not change. They were computed before.
- **New runs of Rounds 3 to 6** are blocked, not wrong: `load_labels` and `verify_cache` compare the frame order with the
  manifest and stop. The hashes inside the damaged `cache.json` match the damaged arrays, so a check of the hashes alone would pass.
- **The A8 command would not repair it.** `build_training_cache` keeps a split if `labels_content_sha256` in its `cache.json` matches
  the labels. The synthetic record carries the real value, so the damaged cache looks finished. Running
  `python -m bragg_spotiflow.a8` again would keep it and copy its counts and hashes into a new package.

## Prevention (as written before the repair)

Done:

- `tiny_study` now replaces `a8_root` as well, with a comment that says why (`tests/rotated_helpers.py:120`).
- All tests of the study ran again after the fix. The time stamps in `sf-bragg-a8-v1` did not change.

Proposed; 2 and 3 are done since, in a stricter form:

1. Remove write permission from the folders of finished runs (`chmod -R a-w`). This also protects against errors of other programs.
2. Add a fixture in `tests/conftest.py` that stops every test whose settings name a folder below the real `<runs>`.
3. Let `write_split` refuse a folder that already exists.

## Proposed recovery (approved and done, see the outcome)

The builder `bragg_spotiflow.a8.training_cache.build_split` recreates the arrays from the intact site and mask files. The whole
cache stage took 19 s in the A8 run. It reads A8 labels of unrotated training views, which this study must not touch, so it is a
separate task.

1. Make a new folder with links to `sites/` and `ignore/` and a copy of `labels.json`, as `round4/smoke.py` does for its small runs.
2. Call `build_split` with this folder as `root`, the training frames in manifest order and the training rows of `tables/frames.parquet`.
3. Compare the 11 hashes, the four counts and the frame order with the recorded values above. NumPy must write the same file
   headers; if a hash differs, compare the arrays themselves and report it.
4. Only if everything agrees: rename the damaged folder to `train.damaged-20261229`, move the new one into its place and run
   `verify_cache(s, "train", frames)`.
5. Record the outcome in `reports/STATUS.md`.
