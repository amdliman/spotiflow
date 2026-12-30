#!/usr/bin/env bash
# The CPU jobs of the backbone comparison. The argument is the step: `prepare` (operators, data, labels, calibration,
# protocol) or `post` (scores, decisions, recount, report). Submitted by slurm/launch_hr_small.sh on half a node.
#SBATCH --job-name=sfhr-cpu
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_hr_small.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${PROJECT_DIR:?}"
: "${1:?no step}"
# Parallelism comes from processes. No GPU is visible, whatever node this runs on.
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_DIR/src" OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$PROJECT_DIR"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.hr_small run "$@"
echo "done $(date -Is)"
