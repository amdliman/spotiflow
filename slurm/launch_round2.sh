#!/usr/bin/env bash
# Launcher of Spotiflow Round 2 (configs/round2.yaml; outputs in <runs>/sf-bragg-round2, v2 is only read).
#
#   bash slurm/launch_round2.sh all                 <- the one command: tests here, then three chained Slurm jobs
#   bash slurm/launch_round2.sh MODE [--gpu-hours H] [--dry-run]
#
#   all        here + sbatch: CPU tests on this node (abort on failure), then
#                      audit (CPU) -> training (one GPU, at most the GPU cap) -> evaluation + report (CPU),
#                      each only after the previous one succeeded. Every request is validated with
#                      `sbatch --test-only` before anything is submitted.
#   check      here:   environment report and the fast CPU tests
#   smoke      here:   isolated end-to-end run on a few frames in <runs>/sf-bragg-round2-smoke (CPU, ~8 min)
#   audit      sbatch: verify the v2 caches, A7 parity, strength scale, audit of saved v2 predictions (CPU)
#   train      sbatch: the GPU job alone (needs a finished audit)
#   resume     sbatch: continue a paused training within the remaining cap, then evaluation + report
#   evaluate   sbatch: evaluation + report alone (needs finished training; resumes where it stopped)
#   report     here:   rebuild REPORT.md, figures and tables from saved outputs
#   status     here:   finished stages, GPU time used, state of every fit
#
#   --gpu-hours H   total GPU cap of this round in hours (default: budget.gpu_hours = 3). This option is the only way
#                   to raise it; the change is recorded in authorization.jsonl. Nothing is resubmitted automatically.
#   --dry-run       print the sbatch commands without submitting or recording anything
#
# Site settings (accounts, QOS, CPU count) come from the optional slurm/site.env shared with v2.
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
export SPOTIFLOW_PREFIX BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
r2() { "$PY" -m bragg_spotiflow.round2 "$@"; }

usage() { sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
MODE="${1:-}"
shift || true
DRY=0
HOURS=""
while (( $# )); do
    case "$1" in
        --dry-run) DRY=1 ;;
        --gpu-hours)
            HOURS="${2:-}"
            shift
            if [[ ! "$HOURS" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then echo "--gpu-hours needs a number of hours" >&2; exit 2; fi ;;
        *) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
case "$MODE" in
    all|check|smoke|audit|train|resume|evaluate|report|status) ;;
    *) usage; exit 2 ;;
esac
EXP=$(sed -n 's/^experiment_id: *\([^ #]*\).*/\1/p' "${BRAGG_ROUND2_CONFIG:-$PROJECT_DIR/configs/round2.yaml}")
: "${EXP:?no experiment_id in the Round 2 configuration}"
RUN="$BRAGG_SPOTIFLOW_RUNS/$EXP"
LOGS="$RUN/logs/slurm"
hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }
die() { echo "$*" >&2; exit 2; }

run_tests() {
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -m pytest -q -m "not slow and not gpu" -p no:cacheprovider \
        "$PROJECT_DIR/tests"
}
need_account() {  # GPU time is charged to the project's "_g" account (as in slurm/launch.sh)
    if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then export SBATCH_ACCOUNT; else unset SBATCH_ACCOUNT; fi
    local base="${SBATCH_ACCOUNT:-$(sacctmgr -nP show user "$USER" format=defaultaccount 2>/dev/null || true)}"
    GPU_ACCOUNT="${GPU_ACCOUNT:-${base:+${base%_g}_g}}"
    : "${GPU_ACCOUNT:?cannot determine the GPU account; set GPU_ACCOUNT in slurm/site.env}"
}
ready() {  # accounts for every submission; for a real one also the duplicate check and the log directory
    need_account
    if (( ! DRY )); then no_other_jobs; mkdir -p "$LOGS"; fi
}
no_other_jobs() {
    local queued
    queued=$(squeue --me -h -o "%i %j %T" | awk '$2 ~ /^sfb2-/')
    if [[ -n "$queued" ]]; then echo "$queued" >&2; die "Round 2 jobs are already queued or running"; fi
}
PREFLIGHT=0
submit() {  # prints the job id; dry run: prints the command; preflight: --test-only, which creates no job
    if (( DRY )); then
        { printf 'sbatch'; printf ' %q' "$@"; echo; } >&2
        echo "DRYRUN"
    elif (( PREFLIGHT )); then
        sbatch --test-only "$@" > "$LOGS/preflight.log" 2>&1 || {
            cat "$LOGS/preflight.log" >&2
            echo "Slurm would reject this request; nothing was submitted" >&2
            return 1; }
        echo "OK"
    else
        sbatch --parsable "$@" | cut -d';' -f1
    fi
}
CPUS="${CPU_CPUS:-128}"
CPU=(-C cpu -q "${CPU_QOS:-shared}" -c "$CPUS" -o "$LOGS/%x-%j.out")
audit_job() {
    submit "${CPU[@]}" -t "${R2_AUDIT_TIME:-02:00:00}" -J sfb2-audit --export=ALL,OMP_NUM_THREADS=2 \
        "$HERE/round2_cpu.sbatch" "audit --workers $(( CPUS / 2 ))"
}
gpu_job() {  # $1 = seconds, $2 = dependency or empty
    local dep=()
    if [[ -n "${2:-}" ]]; then dep=(--dependency="afterok:$2" --kill-on-invalid-dep=yes); fi
    submit -A "$GPU_ACCOUNT" -C gpu -q "${GPU_QOS:-shared}" --gpus=1 -c 32 -t "$(hms "$1")" \
        --export=ALL,GPU_SECONDS="$1" "${dep[@]}" -o "$LOGS/%x-%j.out" "$HERE/round2_gpu.sbatch"
}
evaluate_job() {  # $1 = dependency or empty
    local dep=()
    if [[ -n "${1:-}" ]]; then dep=(--dependency="afterok:$1" --kill-on-invalid-dep=yes); fi
    submit "${CPU[@]}" -t "${R2_EVAL_TIME:-12:00:00}" -J sfb2-evaluate --export=ALL,OMP_NUM_THREADS=32 "${dep[@]}" \
        "$HERE/round2_cpu.sbatch" "evaluate --device cpu --workers $(( CPUS * 3 / 8 ))" "report --notebook"
}
budget() {  # sets LEFT (seconds), CAP (hours), STAGE; applies --gpu-hours
    if [[ -n "$HOURS" ]] && (( ! DRY )); then r2 authorize --gpu-hours "$HOURS" >&2; fi
    local line
    line=$(r2 budget)
    read -r LEFT CAP STAGE <<< "$line"
    if [[ -n "$HOURS" ]] && (( DRY )); then
        LEFT=$(awk -v l="$LEFT" -v c="$CAP" -v h="$HOURS" 'BEGIN { printf "%d", l + 3600 * (h - c) }')
        CAP="$HOURS"
    fi
    case "$STAGE" in locked|trained) die "training is finished ($STAGE); use 'evaluate' or 'report'" ;; esac
    if (( LEFT < 1200 )); then die "only $LEFT s of the GPU cap ($CAP h) are left; add --gpu-hours H"; fi
}

case "$MODE" in
all)
    ready
    budget
    if [[ "$STAGE" != new ]]; then die "training has already started; use 'resume'"; fi
    if (( ! DRY )); then
        echo "== 1/4 environment and CPU tests on $(hostname) (about 4 min)"
        r2 env > "$LOGS/env_login.json"
        run_tests
        # Validate all three requests first, so a rejected one cannot leave half a chain.
        PREFLIGHT=1
        audit_job > /dev/null
        gpu_job "$LEFT" > /dev/null
        evaluate_job > /dev/null
        PREFLIGHT=0
        echo "== requests accepted by Slurm; GPU account $GPU_ACCOUNT, CPU account ${SBATCH_ACCOUNT:-default}"
    fi
    a=$(audit_job)
    g=$(gpu_job "$LEFT" "$a")
    e=$(evaluate_job "$g")
    echo "== submitted: 2/4 audit (CPU) $a -> 3/4 training (GPU, limit $(hms "$LEFT"), cap $CAP h) $g" \
         "-> 4/4 evaluation and report (CPU) $e"
    echo "   progress: bash $HERE/launch_round2.sh status    logs: $LOGS"
    echo "   result:   $PROJECT_DIR/reports/$EXP/REPORT.md (written by the last job)"
    ;;
check)
    r2 env
    run_tests
    ;;
smoke)
    if (( DRY )); then echo "smoke runs on this node and submits nothing"; exit 0; fi
    settings=$(r2 make-smoke)
    eval "$settings"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
    r2 audit --workers 12 > /dev/null
    r2 train --device cpu --workers 8 > /dev/null
    r2 evaluate --device cpu --workers 12
    r2 report --notebook
    r2 status
    ;;
audit)
    ready
    echo "audit (CPU): $(audit_job)"
    ;;
train|resume)
    ready
    if (( ! DRY )); then
        if [[ ! -f "$RUN/audit/audit.json" ]]; then die "the audit has not finished; run 'all' or 'audit'"; fi
    fi
    budget
    if (( ! DRY )); then
        if [[ "$MODE" == resume && "$STAGE" != planned ]]; then
            die "nothing to resume: no plan was frozen; use 'train --gpu-hours H' or 'all'"
        fi
        PREFLIGHT=1
        gpu_job "$LEFT" > /dev/null
        evaluate_job > /dev/null
        PREFLIGHT=0
    fi
    g=$(gpu_job "$LEFT")
    echo "training (GPU, limit $(hms "$LEFT"), cap $CAP h): $g"
    if [[ "$MODE" == resume ]]; then echo "evaluation and report (CPU): $(evaluate_job "$g")"; fi
    ;;
evaluate)
    ready
    if (( ! DRY )); then
        if [[ ! -f "$RUN/training.json" ]]; then die "training has not finished; see 'status'"; fi
    fi
    echo "evaluation and report (CPU): $(evaluate_job)"
    ;;
report)
    r2 report --notebook
    ;;
status)
    r2 status
    squeue --me -h -o "  %i %j %T %M / %l %R" 2>/dev/null | grep ' sfb2-' || true
    ;;
esac
