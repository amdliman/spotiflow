# The failing Round 7 test

> **Fixed on 2026-12-29** as proposed at the end of this page: `make_smoke` links the model cache into the temporary runs folder, so the
> package shortens its path in every checkout. The path check of the export is unchanged, and so is every hashed file of Round 7. In a clone
> with a different name the test passes without any setting: 3 passed in 993 s. The rest of this page describes the state before.

**Result.** `tests/test_round7_miniature.py` fails in this checkout (3 errors), because a path check depends on the name of the
checkout folder. The numbers of Round 7 are not involved. The failure is older than this study, and no file it uses was changed.
The other 184 Round 7 tests pass.
With the documented setting below, the test passes in this checkout as well: 3 passed in 1,647 s, run for this review.

## What the test does

It runs the whole Round 7 chain on synthetic frames, with one interruption, on a CPU (about 20 minutes). Its three tests share one
prepared run (fixture `mini`), so one failure in the chain gives three errors.

## The failure

```text
tests/test_round7_miniature.py:93: AssertionError          (assert code == 0, last call of `run post`)
[...] independent recount
  problem: package: metadata/protocol.json holds an absolute path or address: /pscratch/
[...] NOT verified: <scratch>/pt_test_round7_miniature/round70/mini/package
3 errors in 1139.49s (0:18:59)
```

Training, scoring, decisions and the recount had finished. Only the last check of the package refused.

## Cause

1. `protocol.json` records which file fixes the layer layout of the official model:
   `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs/cache/spotiflow/models/general/config.yaml` (`round7/prepare.py:196`).
2. The synthetic run uses temporary folders but the real model cache (`round7/smoke.py:332` and `342`), so that nothing is downloaded.
3. `known_roots` (`round7/export.py:81`) lists the folders whose names are shortened in the package. In the synthetic run, `<runs>` is a
   temporary folder, so the real cache is not below any listed folder.
4. The replacement works on text, not on folders. One listed text is the path of the checkout.
   - Checkout `…/20_spotiflow`: the cache path starts with these letters and becomes `<project>_runs/cache/…`. It passes by accident.
   - Checkout `…/20_spotiflow_roundb`: nothing matches, the path stays absolute, and `check_package` (`round7/export.py:784`) refuses it.

A real Round 7 run is not affected: there the cache lies below `<runs>`, and the published package holds `<runs>/cache/…`.

## What is known since when

`reports/sf-bragg-roundb/verification.md` describes the same failure and a way around it for Round B (2026-12-29). There the test
passed (3 of 3) after the cache was named by a path that starts with the checkout folder:

```bash
SPOTIFLOW_CACHE_DIR=$PWD/../20_spotiflow_runs/cache/spotiflow python -m pytest tests/test_round7_miniature.py
```

The first run for this study did not use that setting, which explains the failure. The run for this review did, and passed.

## Why the code was left as it is

The test and the code belong to Round 7, and this request was to publish the present state. `round7/export.py` must stay unchanged in
any case: its hash is stored in the finished receipts of Round 7, so a change would make those results count as outdated.

**Possible repair, for the PI to decide:** let `make_smoke` in `round7/smoke.py` link the model cache into the temporary runs folder and
use that link. Then `<runs>` covers the path in every checkout. `round7/smoke.py` is not among the hashed files.
