#!/usr/bin/env bash
# The CPU jobs of Round 7. The first argument is the step: `prepare` (census, integrity, labels, inputs, calibration,
# schedule, frozen protocol), `post` (scores, decision, diagnostics, package, independent recount) or `recount`. Every
# step skips what its receipts vouch for. `post` succeeds only if the recount and the package checks pass. Submitted by
# slurm/launch_round7.sh; the other arguments are those of `python -m bragg_spotiflow.round7 run <step>`.
#SBATCH --job-name=sfb7-cpu
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round7.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${1:?no step}"
# Parallelism comes from processes. No GPU is visible, whatever node this runs on.
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH
cd "${PROJECT_DIR:?}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.round7 run "$@"
echo "done $(date -Is)"
