#!/usr/bin/env bash
# The only GPU job of the experiment: calibrate on the allocated GPU, freeze the equal update count, then train the
# 12 fits in order (seed 0 A1..C2, then seed 1). Its time limit is the whole GPU budget; it is never requeued.
# Ten minutes before the limit Slurm sends USR1 to this shell; it is forwarded to Python, which saves resume.pt for
# the running fit and exits 75 (the fits are then incomplete and the aggregation job does not start).
#SBATCH --job-name=sfb-train
#SBATCH --signal=B:USR1@600
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -uo pipefail
# launch.sh exports the settings (sbatch passes the submission environment); site.env is optional.
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch.sh}" "${BRAGG_SPOTIFLOW_RUNS:?submit through slurm/launch.sh}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"
# The deadline is the earlier of the job's end time as Slurm records it and now + GPU_SECONDS (the budget).
DEADLINE=$(( $(date +%s) + ${GPU_SECONDS:?submit through slurm/launch.sh} ))
END=$(squeue -h -j "${SLURM_JOB_ID:?run under Slurm}" -o %e 2>/dev/null || true)
if [[ "$END" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T ]]; then
    SLURM_END=$(date -d "$END" +%s)
    (( SLURM_END < DEADLINE )) && DEADLINE=$SLURM_END
fi
echo "GPU job ${SLURM_JOB_ID} on $(hostname) at $(date -Is); ends $(date -d "@$DEADLINE" -Is)"
"$PY" -m bragg_spotiflow env > /dev/null || exit 1
"$PY" -m bragg_spotiflow train --device cuda --workers 16 --deadline "$DEADLINE" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null' USR1
trap 'kill -USR1 "$pid" 2>/dev/null' TERM
# `wait` returns early when a trapped signal arrives; keep waiting until Python has exited.
while true; do
    wait "$pid"
    rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
[[ $rc -eq 75 ]] && echo "paused at $(date -Is): fits incomplete; continuing needs more GPU time (launch.sh resume)"
exit $rc
