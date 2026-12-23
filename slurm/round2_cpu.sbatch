#!/usr/bin/env bash
# A CPU job of Round 2: runs `python -m bragg_spotiflow.round2` steps in order (each argument is one step).
# Submitted by slurm/launch_round2.sh, which sets resources and dependencies.
#SBATCH --job-name=sfb2-cpu
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round2.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$PY" -m bragg_spotiflow.round2 env > /dev/null
for step in "$@"; do
    echo "== $(date -Is) python -m bragg_spotiflow.round2 $step"
    # shellcheck disable=SC2086
    "$PY" -m bragg_spotiflow.round2 $step
done
echo "done $(date -Is)"
