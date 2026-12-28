#!/usr/bin/env bash
# The CPU job of Round 6, after the lock: test labels, scoring, bootstrap, decision, figures, the data package and its
# independent recount. It succeeds only if the recount and the package checks pass. Submitted by slurm/launch_round6.sh.
#SBATCH --job-name=sfb6-cpu
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round6.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}"
# Parallelism comes from processes.
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONPATH
cd "${PROJECT_DIR:?}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.round6 run-cpu
echo "done $(date -Is)"
