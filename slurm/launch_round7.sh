#!/usr/bin/env bash
# Launcher of Spotiflow Round 7 (configs/round7.yaml; outputs in <runs>/sf-bragg-round7, earlier runs only read).
#
#   bash slurm/launch_round7.sh all --gpu-hours 6        <- the one command: CPU job -> one GPU job -> CPU job
#   bash slurm/launch_round7.sh MODE [--gpu-hours H] [--dry-run]
#
#   all         submits the missing jobs of the chain: preparation (CPU), the four fits and their inference (one shared
#               A100), evaluation, package and recount (CPU). A job starts only if the one before succeeded. The same
#               command resumes after a pause or failure and never repeats a finished stage.
#   preflight   here:  checks paths, versions, space, cohort size and GPU balance, and validates every request with
#               `sbatch --test-only`. Creates no job and writes nothing.
#   status      here:  finished steps, jobs, GPU balance, decision and the next action. Changes nothing.
#   recount     one CPU job that repeats scores, effects and decisions from the saved tables, without a network.
#               Options: --radius PIXELS --budget FALSE_POSITIVES_PER_FRAME --draws N
#   extensions  after a verified result: the conditional schedule checks whose triggers hold and that fit the rest of
#               the balance. It says why it skips a check, and what the check would cost.
#
#   --gpu-hours H   ceiling of the GPU time of the whole round, failed and earlier jobs included. At most 6, which is
#                   also the default. It is a limit, not a wish: the job requests what the forecast needs.
#   --dry-run       print the plan and the sbatch commands; nothing is submitted, recorded or written
#
# Nothing is requeued or resubmitted automatically. Site settings (accounts, QOS) come from the optional slurm/site.env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
SITE_ENV="${SITE_ENV:-$HERE/site.env}"
export PROJECT_DIR SITE_ENV
case "${1:-}" in
    all|preflight|status|recount|extensions) ;;
    *) sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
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
OMP_NUM_THREADS=4 exec "$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.round7 launch "$@"
