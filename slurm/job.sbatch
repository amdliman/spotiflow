#!/usr/bin/env bash
# One Slurm job that runs several `python -m bragg_spotiflow` steps in order (each argument is one step).
# Submitted by slurm/launch.sh; resources and dependencies are given on the sbatch command line.
#SBATCH --job-name=sfb-job
#SBATCH --open-mode=append
set -euo pipefail
# launch.sh exports the settings (sbatch passes the submission environment); site.env is optional.
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch.sh}" "${BRAGG_SPOTIFLOW_RUNS:?submit through slurm/launch.sh}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
# Every job validates the interpreter, package versions and GPU before doing anything else.
"$PY" -m bragg_spotiflow env > /dev/null
for step in "$@"; do
    echo "== $(date -Is) python -m bragg_spotiflow $step"
    # shellcheck disable=SC2086
    "$PY" -m bragg_spotiflow $step
done
echo "done $(date -Is)"
