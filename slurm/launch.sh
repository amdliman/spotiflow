#!/usr/bin/env bash
# Single launcher of the Spotiflow Bragg experiment.
#
#   slurm/launch.sh MODE [--dry-run] [--here]
#
# Modes (in the order a run uses them):
#   check      here:   interpreter/version/GPU report + CPU test suite (no Slurm)
#   audit      sbatch: full data audit, families, split, manifest, A7 fixture parity, then train/validation
#                      label and input caches (CPU, shared QOS). --here runs it in the current allocation
#                      (e.g. after `salloc -C cpu -q interactive -N 1 -t 3:00:00`).
#   benchmark  sbatch: training-only GPU benchmark (time/update, memory, validation cost, GPU-hour and disk
#                      estimates) and the GPU smoke run in a separate root. Writes no fit.
#   freeze     here:   record the frozen budget/signature after the PI accepts the benchmark (train refuses
#                      to start without it)
#   train      sbatch: the 12 fits as a GPU array (self-requeueing at the time limit) plus the dependent
#                      aggregation job (lock -> test prediction -> scoring/bootstrap -> report), afterok
#   resume     sbatch: resubmit only incomplete fits that are not queued or running, plus aggregation
#   aggregate  sbatch: aggregation alone (all fits must be complete)
#   report     here:   regenerate REPORT.md and figures from saved outputs
#   status     here:   state of every fit, lock and evaluation
#
# Account, QOS, times and paths come from slurm/site.env (copy slurm/site.env.example).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="$(dirname "$HERE")"
export SITE_ENV="${SITE_ENV:-$HERE/site.env}"
[[ -f "$SITE_ENV" ]] || { echo "missing $SITE_ENV: copy slurm/site.env.example and fill it in" >&2; exit 2; }
# shellcheck source=/dev/null
source "$SITE_ENV"
: "${SPOTIFLOW_PREFIX:?set in site.env}" "${BRAGG_SPOTIFLOW_RUNS:?set in site.env}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"

MODE="${1:?usage: slurm/launch.sh MODE [--dry-run] [--here]}"; shift || true
DRY=0; LOCAL=0
for a in "$@"; do
    case "$a" in --dry-run) DRY=1 ;; --here) LOCAL=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac
done
EXP="$("$PY" -c 'from bragg_spotiflow.config import load_config; print(load_config()["experiment_id"])')"
LOGS="$BRAGG_SPOTIFLOW_RUNS/$EXP/logs/slurm"
mkdir -p "$LOGS"

need_account() { : "${SBATCH_ACCOUNT:?set SBATCH_ACCOUNT in site.env}"; export SBATCH_ACCOUNT; }
submit() {  # prints the job id (or a placeholder in dry-run mode)
    if (( DRY )); then { printf 'sbatch'; printf ' %q' "$@"; echo; } >&2; echo "DRYRUN"
    else sbatch --parsable "$@"; fi
}
GPU=(-C gpu -q "${GPU_QOS:-shared}" --gpus=1 -c "${GPU_CPUS:-32}")
CPU=(-C cpu -q "${CPU_QOS:-shared}" -c "${CPU_CPUS:-128}")
WORKERS_GPU=16
WORKERS_CPU=$(( ${CPU_CPUS:-128} / 2 ))

aggregate() {  # $1 = dependency spec or empty
    local dep=()
    [[ -n "${1:-}" ]] && dep=(--dependency="$1" --kill-on-invalid-dep=yes)
    submit "${GPU[@]}" -t "${AGG_TIME:-08:00:00}" -J sfb-aggregate "${dep[@]}" -o "$LOGS/%x-%j.out" \
        "$HERE/job.sbatch" lock "evaluate --stage all --device cuda --workers $WORKERS_GPU" report
}

case "$MODE" in
check)
    "$PY" -m bragg_spotiflow env
    "$PY" -m pytest -q -m "not slow and not gpu" "$PROJECT_DIR/tests"
    ;;
audit)
    steps=("audit --full --workers $WORKERS_CPU" "prepare --workers $WORKERS_CPU")
    if (( LOCAL )); then
        bash "$HERE/job.sbatch" "${steps[@]}"
    else
        need_account
        submit "${CPU[@]}" -t "${AUDIT_TIME:-03:00:00}" -J sfb-audit -o "$LOGS/%x-%j.out" "$HERE/job.sbatch" \
            "${steps[@]}"
    fi
    ;;
benchmark)
    need_account
    submit "${GPU[@]}" -t "${BENCH_TIME:-01:00:00}" -J sfb-benchmark -o "$LOGS/%x-%j.out" "$HERE/job.sbatch" \
        "benchmark --device cuda --microbatch 16 --microbatch 8 --workers $WORKERS_GPU" \
        "smoke --device cuda --workers $WORKERS_GPU"
    ;;
freeze)
    "$PY" -m bragg_spotiflow freeze
    ;;
train)
    need_account
    "$PY" -m bragg_spotiflow freeze --check
    arr=$(submit "${GPU[@]}" -t "${FIT_TIME:-24:00:00}" --array="0-11%${FIT_MAX_CONCURRENT:-12}" \
        -o "$LOGS/%x-%A_%a.out" "$HERE/fit.sbatch")
    agg=$(aggregate "afterok:$arr")
    echo "fits: $arr  aggregation: $agg"
    ;;
resume)
    need_account
    "$PY" -m bragg_spotiflow freeze --check
    todo=$("$PY" -m bragg_spotiflow status --incomplete-indices)
    active=$(squeue --me -h -n sfb-fit -o "%K" 2>/dev/null | tr ',' '\n' | grep -E '^[0-9]+$' || true)
    keep=()
    for i in $todo; do grep -qx "$i" <<<"$active" || keep+=("$i"); done
    if (( ${#keep[@]} == 0 )); then
        echo "no incomplete fit outside the queue; submitting aggregation only if all are complete"
        [[ -z "$todo" ]] && echo "aggregation: $(aggregate "")"
        exit 0
    fi
    list=$(IFS=,; echo "${keep[*]}")
    arr=$(submit "${GPU[@]}" -t "${FIT_TIME:-24:00:00}" --array="$list" -o "$LOGS/%x-%A_%a.out" "$HERE/fit.sbatch")
    agg=$(aggregate "afterok:$arr")
    echo "resumed fits [$list]: $arr  aggregation: $agg"
    ;;
aggregate)
    need_account
    echo "aggregation: $(aggregate "")"
    ;;
report)
    "$PY" -m bragg_spotiflow report
    ;;
status)
    "$PY" -m bragg_spotiflow status
    ;;
*)
    echo "unknown mode $MODE (see the header of slurm/launch.sh)" >&2; exit 2 ;;
esac
