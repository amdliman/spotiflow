#!/usr/bin/env bash
# Launcher of Spotiflow Round 6 (configs/round6.yaml; outputs in <runs>/sf-bragg-round6, earlier runs only read).
#
#   bash slurm/launch_round6.sh all --gpu-hours 4        <- the one command: one GPU job, then one CPU job
#   bash slurm/launch_round6.sh MODE [--gpu-hours H] [--dry-run]
#
#   all        finishes missing CPU checks here (no allocation, a few minutes), reconciles the GPU balance, validates
#              both requests with `sbatch --test-only`, then submits: gpu -> cpu (only if the GPU job succeeds).
#              The same command resumes after a pause or failure, or adds a CPU job that is missing. If the GPU work is
#              finished, it requests no GPU.
#   prepare    here:   only the CPU checks, and their table
#   preflight  here:   forecast, balance and `sbatch --test-only`; creates no job
#   status     here:   finished units, schedule, GPU balance, verdict; changes nothing
#
#   --gpu-hours H   ceiling of the GPU time of the whole round, failed and earlier jobs included. At most 4, which is
#                   also the default. It is a limit, not a wish: the job requests less if the forecast allows it.
#   --dry-run       print the sbatch commands; nothing is submitted or recorded
#
# Nothing is requeued or resubmitted automatically. Site settings (accounts, QOS) come from the optional slurm/site.env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
SITE_ENV="${SITE_ENV:-$HERE/site.env}"
export PROJECT_DIR SITE_ENV
case "${1:-}" in
    all|prepare|preflight|status) ;;
    *) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
set -a       # the settings of the site file must reach Python
# shellcheck source=/dev/null
if [[ -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
set +a
yaml_value() { sed -n "s/^  $1: *\"\{0,1\}\([^ #\"]*\).*/\1/p" "$PROJECT_DIR/configs/experiment.yaml" | head -1; }
SPOTIFLOW_PREFIX="${SPOTIFLOW_PREFIX:-$(yaml_value prefix)}"
BRAGG_SPOTIFLOW_RUNS="${BRAGG_SPOTIFLOW_RUNS:-$(yaml_value runs_root)}"
: "${SPOTIFLOW_PREFIX:?no interpreter prefix}" "${BRAGG_SPOTIFLOW_RUNS:?no runs root}"
export SPOTIFLOW_PREFIX BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
cd "$PROJECT_DIR"
# Few threads: this may be a shared login node.
OMP_NUM_THREADS=4 exec "$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.round6 launch "$@"
