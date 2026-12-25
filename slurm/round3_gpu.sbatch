#!/usr/bin/env bash
# A GPU job of Round 3: one stage on one GPU (calibrate, train, fcunet or test). It is never requeued. Training plans
# to finish inside its share of the GPU ceiling; the signal two and a half minutes before the limit is a backstop
# that saves the running fit (exit 75). Submitted by slurm/launch_round3.sh.
#SBATCH --job-name=sfb3-gpu
#SBATCH --signal=B:USR1@150
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -uo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round3.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${SLURM_JOB_ID:?}"
: "${GPU_SECONDS:?submit through slurm/launch_round3.sh}" "${1:?no stage}"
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
echo "GPU job $SLURM_JOB_ID on $(hostname): $(date -d "@$START" -Is) to $(date -d "@$END" -Is): $1"
echo "commit $(git rev-parse HEAD 2>/dev/null || echo none)"
# shellcheck disable=SC2086
"$PY" -m bragg_spotiflow.round3 $1 --device cuda --job-start "$START" --job-end "$END" &
pid=$!
if [[ "$1" == train* ]]; then trap 'kill -USR1 "$pid" 2>/dev/null' USR1 TERM; else trap '' USR1; fi
# `wait` returns early when a trapped signal arrives; keep waiting until Python has exited.
while true; do
    wait "$pid"
    rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
case $rc in
    0) echo "done $(date -Is)" ;;
    75) echo "training paused $(date -Is): the same launch command resumes it within the ceiling" ;;
    76) echo "the ceiling cannot pay for the matched fits; the message above states the hours it needs" ;;
    77) echo "the FCU-Net benchmark is blocked; Spotiflow training and validation continue without it" ;;
esac
exit $rc
