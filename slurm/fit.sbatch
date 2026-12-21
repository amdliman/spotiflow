#!/usr/bin/env bash
# One of the 12 fits (array index 0..11 = seeds outer, configurations inner: A1-s0 .. C2-s1).
# Ten minutes before the time limit Slurm sends USR1 to this shell; it is forwarded to Python, which saves
# resume.pt and exits 75; the task then requeues itself and continues from the resume file.
#SBATCH --job-name=sfb-fit
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
# launch.sh exports the settings (sbatch passes the submission environment); site.env is optional.
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch.sh}" "${BRAGG_SPOTIFLOW_RUNS:?submit through slurm/launch.sh}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
TASK="${SLURM_ARRAY_TASK_ID:?run as an array task}"
echo "fit task $TASK job ${SLURM_ARRAY_JOB_ID}_${TASK} restart ${SLURM_RESTART_COUNT:-0} on $(hostname) at $(date -Is)"
"$PY" -m bragg_spotiflow env > /dev/null || exit 1
"$PY" -m bragg_spotiflow train --array-index "$TASK" --device cuda --workers 16 &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null' USR1
trap 'kill -USR1 "$pid" 2>/dev/null' TERM
# `wait` returns early when a trapped signal arrives; keep waiting until Python has exited.
while true; do
    wait "$pid"
    rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
if [[ $rc -eq 75 ]]; then
    echo "paused at $(date -Is); requeueing ${SLURM_ARRAY_JOB_ID}_${TASK}"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${TASK}"
fi
exit $rc
