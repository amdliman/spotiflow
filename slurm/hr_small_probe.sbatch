#!/usr/bin/env bash
# Short test before the long training: which batches fit on an 80 GB GPU, and how long an update takes with them.
# `debug` charges the whole node, so the batches 2, 4, 8 and 16 run at the same time, one on each of its four GPUs.
#
#   sbatch -J probe-hrformer slurm/hr_small_probe.sbatch hrformer_s
#   sbatch -J probe-hrvmamba slurm/hr_small_probe.sbatch hrvmamba_s
#SBATCH -q debug
#SBATCH -A m5483_g
#SBATCH -C gpu&hbm80g
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH --no-requeue
#SBATCH -o /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs/hr-small-batch-probe/%x-%j.log
set -uo pipefail
export SYSTEM="${1:?hrformer_s or hrvmamba_s}"
PROJECT_DIR=/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb
export BRAGG_SPOTIFLOW_RUNS=/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs
export OUT="$BRAGG_SPOTIFLOW_RUNS/hr-small-batch-probe/$SLURM_JOB_ID"
export PY=/pscratch/sd/i/iman/0_conda/spotiflow/bin/python
export PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_DIR/src" OMP_NUM_THREADS=2
cd "$PROJECT_DIR" || exit 1
mkdir -p "$OUT"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is); commit $(git rev-parse HEAD), changed files:"
git status --short
cp scripts/hr_small_batch_probe.py slurm/hr_small_probe.sbatch "$OUT/"

# The step ends before the job does, so that the table below is always printed.
srun -n 4 -c 32 --cpu-bind=cores --kill-on-bad-exit=0 -t 27 bash -c '
    batches=(2 4 8 16)
    export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
    exec "$PY" scripts/hr_small_batch_probe.py measure "$SYSTEM" "${batches[SLURM_LOCALID]}" "$OUT"'
rc=$?
"$PY" scripts/hr_small_batch_probe.py table "$OUT" | tee "$OUT/table.md"
echo "end $(date -Is), exit $rc"
exit $rc
