#!/usr/bin/env bash
# The A8 job: tests, labels, training caches, comparison with the label study, and the verified review package.
# Submitted by slurm/launch_a8.sh, which sets the resources. Finished specimens are reused when it runs again.
#SBATCH --job-name=sfa8-labels
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_a8.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${A8_RUN:?}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
# One thread per worker process: the work is split over specimens, not inside NumPy.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
WORKERS=$(( ${SLURM_CPUS_PER_TASK:?} / 2 ))
cd "${PROJECT_DIR:?}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
mkdir -p "$A8_RUN/tests"
"$PY" -m bragg_spotiflow.a8 env > "$A8_RUN/env.json"
echo "== $(date -Is) tests"
"$PY" -m pytest -q -p no:cacheprovider --junitxml "$A8_RUN/tests/junit.xml" tests/test_a8_*.py
echo "== $(date -Is) all stages"
"$PY" -m bragg_spotiflow.a8 run --workers "$WORKERS"
echo "done $(date -Is)"
