#!/usr/bin/env bash
# The CPU job of Round 4, after the lock: test labels, matching, bootstrap, decisions, export, independent recount.
# It succeeds only if the recount verifies the export. Submitted by slurm/launch_round4.sh.
#SBATCH --job-name=sfb4-cpu
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round4.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}"
# Parallelism comes from processes.
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$PY" -m bragg_spotiflow.round4 run-cpu
echo "done $(date -Is)"
