#!/usr/bin/env bash
# One model of the 5-epoch run (configs/hr_small_5_epochs.yaml) on one 80 GB GPU: training, final statistics and
# predictions. Submit the copy in the folder of the run, never this one, so that all jobs use the same sources:
#
#   sbatch -J hrformer-5ep -t 26:00:00 <run folder>/code/slurm/hr_small_train.sbatch hrformer_s
#
# Jobs with the same name run one after another (singleton). A job that reaches its limit saves its state (exit 75), and
# the next one with the same command continues. `scancel --name=hrformer-5ep` stops a model and its waiting jobs.
#SBATCH -q shared
#SBATCH -A m5483_g
#SBATCH -C gpu&hbm80g
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH --dependency=singleton
#SBATCH --signal=B:USR1@300
#SBATCH --no-requeue
#SBATCH -o /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs/sf-bragg-hr-small-5ep-s0-v1/logs/slurm/%x-%j.out
set -uo pipefail
SYSTEM="${1:?spotiflow, hrformer_s or hrvmamba_s}"
export BRAGG_SPOTIFLOW_RUNS="${BRAGG_SPOTIFLOW_RUNS:-/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs}"
RUN="$BRAGG_SPOTIFLOW_RUNS/sf-bragg-hr-small-5ep-s0-v1"
PY="${SPOTIFLOW_PREFIX:-/pscratch/sd/i/iman/0_conda/spotiflow}/bin/python"
# Decoding workers are processes of their own; more threads would only compete with them.
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$RUN/code/src" OMP_NUM_THREADS=2
cd "$RUN/code" || exit 1
END="${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}"
echo "job $SLURM_JOB_ID, $SYSTEM, on $(hostname) from $(date -Is) to $(date -Is -d "@$END")"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 60 \
    >> "$RUN/logs/gpu_util_$SLURM_JOB_ID.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null' EXIT

"$PY" -m bragg_spotiflow.hr_small.epochs train "$SYSTEM" --end "$END" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null' USR1 TERM
# `wait` returns early when a trapped signal arrives; keep waiting until Python has exited.
while true; do
    wait "$pid"
    rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
echo "end $(date -Is), exit $rc (0 complete, 75 saved and paused, 76 stopped for a decision)"
exit $rc
