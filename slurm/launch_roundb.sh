#!/usr/bin/env bash
# Launcher of Spotiflow Round B (outputs in <runs>/<experiment_id> of the configuration, Round A only read).
#
#   bash slurm/launch_roundb.sh MODE [--config FILE] [--stages A,B|auto] [--gpu-hours H] [--approve TEXT] [--dry-run]
#
#   all         settles the plan from the finished Round A and submits what is missing: head families (CPU, only for
#               ranking and refine), one shared A100 for all requested stages, scores and decision (CPU). A job starts
#               only if the one before succeeded. The same command resumes and never repeats a finished unit.
#   preflight   the same checks and `sbatch --test-only`. Creates no job and writes nothing.
#   status      plan, finished units, jobs, GPU balance and decisions. Changes nothing.
#
#   --config    configs/roundb.yaml (default; reference arm of Round A) or configs/roundb_mixed.yaml (exploratory
#               reference Mixed). Every mode names the reference arm in use. All configurations share one GPU budget.
#   --stages    ranking, refine, bright, context, set (D0, D1), diffusion (D2, D3; after `set`). `auto`, the default,
#               is the single next comparison that the routes of the reference arm recommend.
#   --gpu-hours ceiling of the GPU time of the whole round, failures included; at most 4, which is also the default.
#               The job requests what the forecast needs, not the ceiling.
#   --approve   the PI's written reason to run a stage that the routes do not support. It is stored in the plan. It
#               does not open `diffusion`, which always needs a verified D1 result.
#   --dry-run   print the Slurm commands; nothing is submitted, recorded or written
#
# The jobs run one after another in this terminal (interactive QOS, almost no waiting): start it inside tmux. With
# GPU_QOS=shared CPU_QOS=regular in front, the launcher submits an unattended chain instead, which waits in the queue.
# Nothing is requeued automatically. Site settings (accounts, QOS) come from the optional slurm/site.env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
SITE_ENV="${SITE_ENV:-$HERE/site.env}"
export PROJECT_DIR SITE_ENV
case "${1:-}" in
    all|preflight|status) ;;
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
# The environment has the main checkout installed; this checkout must win, also in the jobs and their workers.
export PYTHONPATH="$PROJECT_DIR/src"
cd "$PROJECT_DIR"
# Few threads: this may be a shared login node.
OMP_NUM_THREADS=4 exec "$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.roundb launch "$@"
