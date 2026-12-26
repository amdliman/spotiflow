#!/usr/bin/env bash
# Launcher of Spotiflow Round 4 (configs/round4.yaml; outputs in <runs>/sf-bragg-round4-short, earlier runs only read).
#
#   bash slurm/launch_round4.sh all                 <- the one command: one GPU job, then one CPU job
#   bash slurm/launch_round4.sh MODE [--gpu-hours H] [--dry-run]
#
#   all        sbatch: gpu (preflight and timing, M0 parity, 2-epoch screen of every arm, 4-epoch confirmation of the
#                      winner, the lock, one test pass of M0 and the winner) -> cpu (test labels, matching, bootstrap,
#                      export, recount).
#                      Finished units are skipped, so the same command resumes after a pause or a failure. The CPU job
#                      starts only if the GPU job succeeds. Every request is validated with `sbatch --test-only` first.
#   preflight  here:   validate the requests with `sbatch --test-only`; creates no job
#   status     here:   finished units, hours, decision; refreshes the job accounting once no job is queued
#
#   --gpu-hours H   ceiling of all GPU time of the run (default: resources.gpu_hours_ceiling = 4). This option is the
#                   only way to change it; the value is recorded in authorization.jsonl. Nothing is resubmitted
#                   automatically.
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
CONFIG="${BRAGG_ROUND4_CONFIG:-$PROJECT_DIR/configs/round4.yaml}"
SPOTIFLOW_PREFIX="${SPOTIFLOW_PREFIX:-$(yaml_value prefix "$PROJECT_DIR/configs/experiment.yaml")}"
BRAGG_SPOTIFLOW_RUNS="${BRAGG_SPOTIFLOW_RUNS:-$(yaml_value runs_root "$PROJECT_DIR/configs/experiment.yaml")}"
: "${SPOTIFLOW_PREFIX:?no interpreter prefix}" "${BRAGG_SPOTIFLOW_RUNS:?no runs root}"
export SPOTIFLOW_PREFIX BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
r4() { "$PY" -m bragg_spotiflow.round4 "$@"; }
die() { echo "$*" >&2; exit 2; }
hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }
usage() { sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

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
queued_jobs() { squeue --me -h -o "%i %j %T" | awk '$2 ~ /^sfb4-/'; }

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
        submit) answer=$(sbatch --parsable "$@"); echo "${answer%%;*}" ;;
    esac
}
todo() { [[ " $PENDING " == *" $1 "* ]]; }
GPU_ID=""
CPU_ID=""
chain() {
    local deps=()
    GPU_ID=""
    CPU_ID=""
    if todo gpu; then
        GPU_ID=$(submit -A "$GPU_ACCOUNT" -C gpu -q "${GPU_QOS:-shared}" --gpus=1 -c "$(yaml_value gpu_cpus "$CONFIG")" \
            -t "$(hms "$GPU_SECONDS")" -J sfb4-gpu -o "$LOGS/%x-%j.out" \
            --export=ALL,GPU_SECONDS="$GPU_SECONDS" "$HERE/round4_gpu.sbatch")
        if [[ "$KIND" == submit ]]; then r4 record-job --job "$GPU_ID" --name sfb4-gpu; fi
    fi
    if todo cpu; then
        # The id does not exist yet while requests are only tested.
        if [[ -n "$GPU_ID" && "$KIND" != test ]]; then
            deps=("--dependency=afterok:$GPU_ID" --kill-on-invalid-dep=yes)
        fi
        CPU_ID=$(submit -C cpu -q "${CPU_QOS:-shared}" -c "$CPUS" -t "$CPU_TIME" -J sfb4-cpu -o "$LOGS/%x-%j.out" \
            "${deps[@]}" --export=ALL "$HERE/round4_cpu.sbatch")
        if [[ "$KIND" == submit ]]; then r4 record-job --job "$CPU_ID" --name sfb4-cpu; fi
    fi
}

case "$MODE" in
all|preflight)
    need_account
    if [[ -n "$HOURS" && "$MODE" == all ]] && (( ! DRY )); then r4 authorize --gpu-hours "$HOURS"; fi
    PENDING=$(r4 pending)
    if [[ -z "$PENDING" ]]; then echo "the run is complete and verified; see: bash $HERE/launch_round4.sh status"; exit 0; fi
    read -r GPU_SECONDS USED CEILING EXPECTED WORST <<< "$(r4 request)"
    if todo gpu; then
        (( GPU_SECONDS >= 3600 )) || die "only ${USED} of ${CEILING} GPU-h are left unused; add --gpu-hours H"
        echo "GPU hours still needed: expected $EXPECTED, worst case $WORST; used $USED of $CEILING"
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
    mkdir -p "$LOGS"
    # One launcher at a time, and never beside a queued or running Round 4 job.
    exec 9> "$RUN/launch.lock"
    flock -n 9 || die "another Round 4 launcher is running"
    queued=$(queued_jobs)
    if [[ -n "$queued" ]]; then echo "$queued" >&2; die "Round 4 jobs are already queued or running"; fi
    KIND=submit
    chain
    if [[ -n "$GPU_ID" ]]; then echo "  submitted $GPU_ID  sfb4-gpu  ($(hms "$GPU_SECONDS"), 1 GPU, shared)"; fi
    if [[ -n "$CPU_ID" ]]; then echo "  submitted $CPU_ID  sfb4-cpu  ($CPU_TIME, $CPUS threads, shared)"; fi
    echo "progress: bash $HERE/launch_round4.sh status    logs: $LOGS"
    echo "result:   $PROJECT_DIR/reports/$EXP and $PROJECT_DIR/reports/$EXP.zip (written by the CPU job)"
    ;;
status)
    r4 status
    queued=$(queued_jobs)
    if [[ -n "$queued" ]]; then
        squeue --me -h -o "  %i %j %T %M / %l %R" | grep ' sfb4-'
    else
        r4 account
    fi
    ;;
esac
