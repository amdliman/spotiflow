#!/usr/bin/env bash
# Launcher of Spotiflow Round 5 (configs/round5.yaml; outputs in <runs>/sf-bragg-round5, earlier runs only read).
#
#   bash slurm/launch_round5.sh all --gpu-hours 5       <- the one command: one GPU job, then one CPU job
#   bash slurm/launch_round5.sh MODE [--gpu-hours H] [--dry-run]
#
#   all        sbatch: gpu (calibration, audits, every fit and head, validation decisions, the lock, one test pass)
#                      -> cpu (test labels, scoring, bootstrap, package, independent recount).
#                      Finished units are skipped, so the same command resumes after a pause or a failure. The CPU job
#                      starts only if the GPU job succeeds. If only the GPU job got into the queue, the same command
#                      adds the missing CPU job behind it. Every request is checked with `sbatch --test-only` first.
#   preflight  here:   validate the requests with `sbatch --test-only`; creates no job and records nothing
#   status     here:   finished units, hours, decisions; refreshes the job accounting once no job is queued
#
#   --gpu-hours H   ceiling of all GPU time of the run, retries included (default: resources.gpu_hours_ceiling). The
#                   value is recorded in authorization.jsonl when jobs are submitted. The GPU job never runs past it,
#                   nothing is shortened to fit, and nothing is resubmitted automatically.
#   --dry-run       print the sbatch commands without submitting or recording anything
#
# Site settings (accounts, QOS) come from the optional slurm/site.env shared with the earlier rounds.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
SITE_ENV="${SITE_ENV:-$HERE/site.env}"
export PROJECT_DIR SITE_ENV
# shellcheck source=/dev/null
if [[ -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
yaml_value() { sed -n "s/^  $1: *\"\{0,1\}\([^ #\"]*\).*/\1/p" "$2" | head -1; }
CONFIG="${BRAGG_ROUND5_CONFIG:-$PROJECT_DIR/configs/round5.yaml}"
SPOTIFLOW_PREFIX="${SPOTIFLOW_PREFIX:-$(yaml_value prefix "$PROJECT_DIR/configs/experiment.yaml")}"
BRAGG_SPOTIFLOW_RUNS="${BRAGG_SPOTIFLOW_RUNS:-$(yaml_value runs_root "$PROJECT_DIR/configs/experiment.yaml")}"
: "${SPOTIFLOW_PREFIX:?no interpreter prefix}" "${BRAGG_SPOTIFLOW_RUNS:?no runs root}"
export SPOTIFLOW_PREFIX BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
r5() { OMP_NUM_THREADS=1 "$PY" -m bragg_spotiflow.round5 "$@"; }
die() { echo "$*" >&2; exit 2; }
hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }
usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

MODE="${1:-}"
shift || true
DRY=0
HOURS=""
while (( $# )); do
    case "$1" in
        --dry-run) DRY=1 ;;
        --gpu-hours)
            HOURS="${2:-}"
            shift || true
            [[ "$HOURS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "--gpu-hours needs a number of hours" ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
    shift
done
case "$MODE" in
    all|preflight|status) ;;
    *) usage; exit 2 ;;
esac
EXP=$(sed -n 's/^experiment_id: *\([^ #]*\).*/\1/p' "$CONFIG")
: "${EXP:?no experiment_id in $CONFIG}"
RUN="$BRAGG_SPOTIFLOW_RUNS/$EXP"
LOGS="$RUN/logs/slurm"
CPUS="$(yaml_value cpu_cpus "$CONFIG")"
CPU_TIME="$(yaml_value cpu_walltime "$CONFIG")"

need_account() {  # GPU time is charged to the project's "_g" account (as in the earlier launchers)
    if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then export SBATCH_ACCOUNT; else unset SBATCH_ACCOUNT; fi
    local base="${SBATCH_ACCOUNT:-$(sacctmgr -nP show user "$USER" format=defaultaccount 2>/dev/null || true)}"
    GPU_ACCOUNT="${GPU_ACCOUNT:-${base:+${base%_g}_g}}"
    : "${GPU_ACCOUNT:?cannot determine the GPU account; set GPU_ACCOUNT in slurm/site.env}"
}
queued_jobs() { squeue --me -h -o "%i %j %T" | awk '$2 ~ /^sfb5-/'; }

KIND=submit        # submit | test (sbatch --test-only, creates no job) | print
submit() {         # prints the job id
    local answer
    case "$KIND" in
        print) { printf 'sbatch'; printf ' %q' "$@"; echo; } >&2; echo "ID" ;;
        test)
            answer=$(sbatch --test-only "$@" 2>&1) || {
                echo "$answer" >&2
                echo "Slurm would reject this request; nothing was submitted" >&2
                return 1; }
            echo "OK" ;;
        submit)
            answer=$(sbatch --parsable "$@") || return 1
            echo "${answer%%;*}" ;;
    esac
}
todo() { [[ " $PENDING " == *" $1 "* ]]; }
WAIT_FOR=""        # a GPU job of this run that is already in the queue
chain() {
    local deps=() gpu_id="$WAIT_FOR" cpu_id=""
    if todo gpu && [[ -z "$WAIT_FOR" ]]; then
        gpu_id=$(submit -A "$GPU_ACCOUNT" -C gpu -q "${GPU_QOS:-shared}" --gpus=1 -c "$(yaml_value gpu_cpus "$CONFIG")" \
            -t "$(hms "$GPU_SECONDS")" -J sfb5-gpu -o "$LOGS/%x-%j.out" \
            --export=ALL,GPU_SECONDS="$GPU_SECONDS" "$HERE/round5_gpu.sbatch") || return 1
        if [[ "$KIND" == submit ]]; then
            r5 record-job --job "$gpu_id" --name sfb5-gpu
            echo "  submitted $gpu_id  sfb5-gpu  ($(hms "$GPU_SECONDS"), 1 GPU, shared)"
        fi
    fi
    if todo cpu; then
        # The id does not exist yet while requests are only tested.
        if [[ -n "$gpu_id" && "$KIND" != test ]]; then
            deps=("--dependency=afterok:$gpu_id" --kill-on-invalid-dep=yes)
        fi
        cpu_id=$(submit -C cpu -q "${CPU_QOS:-shared}" -c "$CPUS" -t "$CPU_TIME" -J sfb5-cpu \
            -o "$LOGS/%x-%j.out" "${deps[@]}" --export=ALL "$HERE/round5_cpu.sbatch") || {
            if [[ "$KIND" == submit && -n "$gpu_id" ]]; then
                echo "the CPU job was not accepted; GPU job $gpu_id stays queued. The same command adds the CPU job" >&2
            fi
            return 1; }
        if [[ "$KIND" == submit ]]; then
            r5 record-job --job "$cpu_id" --name sfb5-cpu
            echo "  submitted $cpu_id  sfb5-cpu  ($CPU_TIME, $CPUS threads, shared${gpu_id:+, after $gpu_id})"
        fi
    fi
}

case "$MODE" in
all|preflight)
    need_account
    PENDING=$(r5 pending)
    if [[ -z "$PENDING" ]]; then echo "the run is complete and verified; see: bash $HERE/launch_round5.sh status"; exit 0; fi
    REQUEST=$(r5 request ${HOURS:+--gpu-hours "$HOURS"})
    read -r GPU_SECONDS USED CEILING EXPECTED WORST <<< "$REQUEST"
    if [[ "$MODE" == all ]] && (( ! DRY )); then
        # One launcher at a time, and never a second job of the same kind.
        mkdir -p "$LOGS"
        exec 9> "$RUN/launch.lock"
        flock -n 9 || die "another Round 5 launcher is running"
        QUEUED=$(queued_jobs)
        if [[ -n "$QUEUED" ]]; then
            WAIT_FOR=$(awk '$2 == "sfb5-gpu" {print $1; exit}' <<< "$QUEUED")
            if grep -q ' sfb5-cpu ' <<< "$QUEUED" || [[ -z "$WAIT_FOR" ]]; then
                echo "$QUEUED" >&2
                die "Round 5 jobs are already queued or running"
            fi
            echo "GPU job $WAIT_FOR is already in the queue; only the CPU job is added"
        fi
    fi
    if todo gpu && [[ -z "$WAIT_FOR" ]]; then
        (( GPU_SECONDS >= 3600 )) || die "used $USED of $CEILING GPU-h; still needed: expected $EXPECTED, worst case" \
            "$WORST. Raise the ceiling with --gpu-hours H"
        echo "GPU hours still needed: expected $EXPECTED, worst case $WORST; used $USED of $CEILING"
        if awk "BEGIN {exit !($USED + $WORST > $CEILING)}"; then
            echo "note: the ceiling does not cover every optional part. Parts that do not fit are skipped and recorded;" \
                "the core and the test come first"
        fi
    fi
    if (( DRY )); then
        KIND=print
        chain
        exit 0
    fi
    # Validate every request first, so a rejected one cannot leave half a chain.
    KIND=test
    chain
    echo "requests accepted by Slurm for: $PENDING"
    echo "GPU account $GPU_ACCOUNT, CPU account ${SBATCH_ACCOUNT:-default}"
    if [[ "$MODE" == preflight ]]; then echo "preflight only: no job was created"; exit 0; fi
    if [[ -n "$HOURS" ]]; then r5 authorize --gpu-hours "$HOURS"; fi
    KIND=submit
    chain
    echo "progress: bash $HERE/launch_round5.sh status    logs: $LOGS"
    echo "result:   $PROJECT_DIR/reports/$EXP and $PROJECT_DIR/reports/$EXP.zip (written by the CPU job)"
    ;;
status)
    r5 status
    QUEUED=$(queued_jobs)
    if [[ -n "$QUEUED" ]]; then
        squeue --me -h -o "  %i %j %T %M / %l %R" | grep ' sfb5-'
    else
        r5 account
    fi
    ;;
esac
