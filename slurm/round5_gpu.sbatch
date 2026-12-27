#!/usr/bin/env bash
# The GPU job of Round 5: calibration, audits beside the fits, every detector and head, the validation decisions, the
# lock and the single test inference pass, on one GPU. It is never requeued. No unit starts if it cannot finish inside
# the job; the signal two and a half minutes before the limit saves the running fit (exit 75). `nvidia-smi` is sampled
# every 15 s for the utilization record. Submitted by slurm/launch_round5.sh.
#SBATCH --job-name=sfb5-gpu
#SBATCH --signal=B:USR1@150
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -uo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round5.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${SLURM_JOB_ID:?}"
: "${GPU_SECONDS:?submit through slurm/launch_round5.sh}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
# Decoding workers are processes of their own; more threads would only compete with them.
export OMP_NUM_THREADS=2
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
# Slurm's own record of start and end, so the time before Python starts is charged as well.
START=$(date +%s)
S=$(squeue -h -j "$SLURM_JOB_ID" -o %S 2>/dev/null || true)
E=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null || true)
ISO='^[0-9]{4}-[0-9]{2}-[0-9]{2}T'
if [[ "$S" =~ $ISO ]]; then START=$(date -d "$S" +%s); fi
END=$(( START + GPU_SECONDS ))
if [[ "$E" =~ $ISO ]]; then END=$(date -d "$E" +%s); fi
echo "GPU job $SLURM_JOB_ID on $(hostname): $(date -d "@$START" -Is) to $(date -d "@$END" -Is)"
echo "commit $(git rev-parse HEAD 2>/dev/null || echo none)"

LOGS=$("$PY" -c 'from bragg_spotiflow.round5.settings import load_settings; print(load_settings().layout.logs)') || exit 1
mkdir -p "$LOGS"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
    --format=csv,noheader,nounits -l 15 >> "$LOGS/gpu_util_$SLURM_JOB_ID.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null' EXIT

"$PY" -m bragg_spotiflow.round5 run-gpu --device cuda --job-start "$START" --job-end "$END" &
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
    75) echo "paused $(date -Is): the same launch command resumes from here within the ceiling" ;;
    76) echo "not feasible as configured; the message above states why. No fit was shortened or removed" ;;
esac
exit $rc
