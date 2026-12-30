#!/usr/bin/env bash
# The GPU job of the backbone comparison: numerical checks, memory and timing with throwaway models, the choice of the
# passes, then every fit and prediction on one shared GPU. It is never requeued. The signal before the limit saves the
# running fit (exit 75). Submitted by slurm/launch_hr_small.sh; the arguments are those of
# `python -m bragg_spotiflow.hr_small run gpu`.
#SBATCH --job-name=sfhr-gpu
#SBATCH --signal=B:USR1@150
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -uo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_hr_small.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${SLURM_JOB_ID:?}"
: "${BRAGG_HR_SMALL_TOKEN:?submit through slurm/launch_hr_small.sh}" "${PROJECT_DIR:?}"
# Decoding workers are processes of their own; more threads would only compete with them.
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_DIR/src" OMP_NUM_THREADS=2
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "$PROJECT_DIR" || exit 1
echo "GPU job $SLURM_JOB_ID on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
LOGS=$("$PY" -c 'from bragg_spotiflow.hr_small.settings import load_study; print(load_study().layout.logs)') || exit 1
mkdir -p "$LOGS"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
    --format=csv,noheader,nounits -l 15 >> "$LOGS/gpu_util_$SLURM_JOB_ID.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null' EXIT

"$PY" -m bragg_spotiflow.hr_small run gpu --device cuda "$@" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null' USR1 TERM
# `wait` returns early when a trapped signal arrives; keep waiting until Python has exited.
while true; do
    wait "$pid"
    rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
case $rc in
    0) echo "done $(date -Is)" ;;
    75) echo "paused $(date -Is): the launch command resumes from here within the remaining balance" ;;
    76) echo "stopped before any further fit; the message above states why. No fit was shortened or removed" ;;
esac
exit $rc
