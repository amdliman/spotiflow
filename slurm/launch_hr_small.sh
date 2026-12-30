#!/usr/bin/env bash
# Launcher of the comparison of HRFormer-Small and HRVMamba-Small with the Spotiflow U-Net (configs/hr_small.yaml).
#
#   bash slurm/launch_hr_small.sh compare [--preflight | --dry-run] [--gpu-hours H]
#   bash slurm/launch_hr_small.sh status
#
#   compare     CPU preparation, one shared A100 for checks, timing, three fits and their predictions, CPU evaluation
#               and report. It continues in another GPU session if one interactive allocation (4 h) is not enough.
#   status      finished jobs, schedule, fits, result, queue and GPU balance. Changes nothing.
#
#   --preflight all checks and `srun` or `sbatch --test-only`; creates no job and writes nothing
#   --dry-run   print the Slurm commands; nothing is submitted, recorded or written
#   --gpu-hours cumulative GPU limit of this study; at most 8, which is also the default
#
# The jobs run one after another in this terminal (interactive QOS, short queues): start it inside tmux. With
# GPU_QOS=shared CPU_QOS=shared in front, the launcher submits an unattended chain instead, which waits in the queue.
# A job starts only if the one before succeeded. Nothing is requeued automatically: the same command resumes, skips
# finished work and stays within the GPU balance. Accounts and QOS can be set in the optional slurm/site.env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
SITE_ENV="${SITE_ENV:-$HERE/site.env}"
export PROJECT_DIR SITE_ENV
case "${1:-}" in
    compare|status) ;;
    *) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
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
OMP_NUM_THREADS=4 exec "$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.hr_small launch "$@"
