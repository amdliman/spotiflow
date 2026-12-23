#!/usr/bin/env bash
# The GPU job of Round 2: load the verified caches, calibrate E1 and E2, freeze the plan, train the paired fits.
# Its time limit is what is left of the authorized GPU cap. It is never requeued. Training plans to finish before the
# reserve; the signal two and a half minutes before the limit is a backstop that saves the running fit (exit 75).
#SBATCH --job-name=sfb2-train
#SBATCH --signal=B:USR1@150
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -uo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round2.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}" "${SLURM_JOB_ID:?}"
: "${GPU_SECONDS:?submit through slurm/launch_round2.sh}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
# Slurm's own record of start and end, so the time before Python starts is charged to the cap as well.
START=$(date +%s)
S=$(squeue -h -j "$SLURM_JOB_ID" -o %S 2>/dev/null || true)
E=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null || true)
ISO='^[0-9]{4}-[0-9]{2}-[0-9]{2}T'
if [[ "$S" =~ $ISO ]]; then START=$(date -d "$S" +%s); fi
END=$(( START + GPU_SECONDS ))
if [[ "$E" =~ $ISO ]]; then END=$(date -d "$E" +%s); fi
echo "GPU job $SLURM_JOB_ID on $(hostname): $(date -d "@$START" -Is) to $(date -d "@$END" -Is)"
echo "commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$PY" -m bragg_spotiflow.round2 train --device cuda --workers 16 --job-start "$START" --job-end "$END" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null' USR1 TERM
# `wait` returns early when a trapped signal arrives; keep waiting until Python has exited.
while true; do
    wait "$pid"
    rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
case $rc in
    75) echo "paused $(date -Is): run 'launch_round2.sh resume' (within the cap) or add --gpu-hours H" ;;
    76) echo "the cap cannot pay for the paired comparison; the message above states the budget it needs" ;;
esac
exit $rc
