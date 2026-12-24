#!/usr/bin/env bash
# Launcher of the A8 labels (configs/a8.yaml; outputs in <runs>/sf-bragg-a8-v1, v2 and Round 2 are only read).
#
#   bash slurm/launch_a8.sh submit              <- the one command: one CPU job with tests, labels, checks and export
#   bash slurm/launch_a8.sh submit --dry-run       print the sbatch command, change nothing
#   bash slurm/launch_a8.sh submit --test-only     let Slurm validate the request, submit nothing
#   bash slurm/launch_a8.sh status                 finished stages, timing and the job's state
#
# A repeated submission reuses finished specimens. Site settings (SBATCH_ACCOUNT, CPU_QOS, CPU_CPUS) come from the
# optional slurm/site.env; A8_TIME changes the time limit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
SITE_ENV="${SITE_ENV:-$HERE/site.env}"
export PROJECT_DIR SITE_ENV
# shellcheck source=/dev/null
if [[ -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
yaml_value() { sed -n "s/^  $1: *\([^ #]*\).*/\1/p" "$PROJECT_DIR/configs/experiment.yaml" | head -1; }
SPOTIFLOW_PREFIX="${SPOTIFLOW_PREFIX:-$(yaml_value prefix)}"
BRAGG_SPOTIFLOW_RUNS="${BRAGG_SPOTIFLOW_RUNS:-$(yaml_value runs_root)}"
: "${SPOTIFLOW_PREFIX:?no interpreter prefix}" "${BRAGG_SPOTIFLOW_RUNS:?no runs root}"
EXP=$(sed -n 's/^experiment_id: *\([^ #]*\).*/\1/p' "$PROJECT_DIR/configs/a8.yaml")
A8_RUN="$BRAGG_SPOTIFLOW_RUNS/${EXP:?no experiment_id in configs/a8.yaml}"
export SPOTIFLOW_PREFIX BRAGG_SPOTIFLOW_RUNS A8_RUN PYTHONNOUSERSITE=1
unset PYTHONPATH BRAGG_A8_CONFIG
if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then export SBATCH_ACCOUNT; else unset SBATCH_ACCOUNT; fi
LOGS="$A8_RUN/logs/slurm"
PACKAGE="$PROJECT_DIR/reports/sf-bragg-a8/visual_review_data"
REQUEST=(-C cpu -q "${CPU_QOS:-shared}" -c "${CPU_CPUS:-128}" -t "${A8_TIME:-01:00:00}" -J sfa8-labels
         -o "$LOGS/%x-%j.out" --export=ALL "$HERE/a8_cpu.sbatch")
usage() { sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

case "${1:-} ${2:-}" in
"submit --dry-run")
    printf 'sbatch'; printf ' %q' "${REQUEST[@]}"; echo
    ;;
"submit --test-only")
    sbatch --test-only "${REQUEST[@]}"
    ;;
"submit ")
    queued=$(squeue --me -h -o "%i %j %T" | awk '$2 ~ /^sfa8-/')
    if [[ -n "$queued" ]]; then echo "an A8 job is already queued or running: $queued" >&2; exit 2; fi
    mkdir -p "$LOGS"
    sbatch --test-only "${REQUEST[@]}" > "$LOGS/preflight.log" 2>&1 || {
        cat "$LOGS/preflight.log" >&2
        echo "Slurm would reject this request; nothing was submitted" >&2
        exit 1; }
    job=$(sbatch --parsable "${REQUEST[@]}" | cut -d';' -f1)
    echo "submitted CPU job $job"
    echo "   log:      $LOGS/sfa8-labels-$job.out"
    echo "   progress: bash $HERE/launch_a8.sh status"
    echo "   caches:   $A8_RUN"
    echo "   package:  $PACKAGE (finished and verified when COMPLETE.json exists)"
    echo "   to commit: paths listed in $A8_RUN/commit_paths.txt"
    ;;
"status ")
    "$SPOTIFLOW_PREFIX/bin/python" -m bragg_spotiflow.a8 status
    squeue --me -h -o "  %i %j %T %M / %l %R" 2>/dev/null | grep ' sfa8-' || true
    ;;
*)
    usage >&2
    exit 2
    ;;
esac
