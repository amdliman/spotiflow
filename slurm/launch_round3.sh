#!/usr/bin/env bash
# Launcher of Spotiflow Round 3 (configs/round3.yaml; outputs in <runs>/sf-bragg-round3, earlier runs are only read).
#
#   bash slurm/launch_round3.sh all                 <- the one command: submits every unfinished stage as a job chain
#   bash slurm/launch_round3.sh MODE [--gpu-hours H] [--dry-run]
#
#   all        sbatch: checks (CPU, with the tests) -> calibrate (GPU) -> train seeds 0 and 1 (GPU) -> validate (CPU)
#                      checks -> fcunet-prepare (CPU) -> fcunet (GPU)
#                      both -> lock (CPU) -> test (GPU) -> final (CPU: scoring, figures, export)
#                      Finished stages are skipped, so the same command resumes after any failure. A blocked FCU-Net
#                      stops only lock, test and final. Every request is validated with `sbatch --test-only` first.
#   preflight  here:   validate all requests with `sbatch --test-only`; creates no job
#   check      here:   environment report and the fast CPU tests of Round 3
#   smoke      here:   isolated end-to-end run on a few frames in <runs>/sf-bragg-round3-smoke (needs a GPU)
#   status     here:   finished stages, GPU time, fits, selection, verdict
#
#   --gpu-hours H   ceiling of calibration plus all six fits (default: budget.gpu_hours = 7). This option is the only
#                   way to change it; the value is recorded in authorization.jsonl. FCU-Net and test inference are
#                   charged separately. Nothing is resubmitted automatically.
#   --dry-run       print the sbatch commands without submitting or recording anything
#
# Site settings (accounts, QOS, CPU count) come from the optional slurm/site.env shared with the earlier rounds.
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
r3() { "$PY" -m bragg_spotiflow.round3 "$@"; }
die() { echo "$*" >&2; exit 2; }
hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }
usage() { sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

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
    all|preflight|check|smoke|status) ;;
    *) usage; exit 2 ;;
esac
EXP=$(sed -n 's/^experiment_id: *\([^ #]*\).*/\1/p' "${BRAGG_ROUND3_CONFIG:-$PROJECT_DIR/configs/round3.yaml}")
: "${EXP:?no experiment_id in the Round 3 configuration}"
LOGS="$BRAGG_SPOTIFLOW_RUNS/$EXP/logs/slurm"
CPUS="${CPU_CPUS:-128}"

need_account() {  # GPU time is charged to the project's "_g" account (as in the earlier launchers)
    if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then export SBATCH_ACCOUNT; else unset SBATCH_ACCOUNT; fi
    local base="${SBATCH_ACCOUNT:-$(sacctmgr -nP show user "$USER" format=defaultaccount 2>/dev/null || true)}"
    GPU_ACCOUNT="${GPU_ACCOUNT:-${base:+${base%_g}_g}}"
    : "${GPU_ACCOUNT:?cannot determine the GPU account; set GPU_ACCOUNT in slurm/site.env}"
}
no_other_jobs() {
    local queued
    queued=$(squeue --me -h -o "%i %j %T" | awk '$2 ~ /^sfb3-/')
    if [[ -n "$queued" ]]; then echo "$queued" >&2; die "Round 3 jobs are already queued or running"; fi
}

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
DEPS=()
after() {          # sets DEPS from the given job ids; an empty id is a finished stage
    local ids="" id
    DEPS=()
    for id in "$@"; do if [[ -n "$id" ]]; then ids="$ids:$id"; fi; done
    # Ids do not exist yet while requests are only tested.
    if [[ -n "$ids" && "$KIND" != test ]]; then DEPS=("--dependency=afterok$ids" --kill-on-invalid-dep=yes); fi
}
cpu_job() {        # name, time limit, steps... (uses DEPS)
    local name="$1" limit="$2"
    shift 2
    submit -C cpu -q "${CPU_QOS:-shared}" -c "$CPUS" -t "$limit" -J "sfb3-$name" -o "$LOGS/%x-%j.out" \
        "${DEPS[@]}" --export=ALL "$HERE/round3_cpu.sbatch" "$@"
}
gpu_job() {        # name, seconds, step (uses DEPS)
    submit -A "$GPU_ACCOUNT" -C gpu -q "${GPU_QOS:-shared}" --gpus=1 -c 32 -t "$(hms "$2")" -J "sfb3-$1" \
        -o "$LOGS/%x-%j.out" "${DEPS[@]}" --export=ALL,GPU_SECONDS="$2" "$HERE/round3_gpu.sbatch" "$3"
}
todo() { [[ " $PENDING " == *" $1 "* ]]; }
declare -A ID
chain() {          # one job per pending stage; ID[stage] stays empty for finished stages
    local s
    for s in checks calibrate train-s0 train-s1 validate fcunet-prepare fcunet lock test final; do ID[$s]=""; done
    if todo checks; then
        after
        ID[checks]=$(cpu_job checks 01:30:00 tests "checks --workers 48")
    fi
    if todo calibrate; then
        after "${ID[checks]}"
        ID[calibrate]=$(gpu_job calibrate "$CALIBRATION" "calibrate --workers 16")
    fi
    after "${ID[checks]}" "${ID[calibrate]}"
    if todo train-s0; then ID[train-s0]=$(gpu_job train-s0 "$TRAIN0" "train --seed 0 --workers 16"); fi
    if todo train-s1; then ID[train-s1]=$(gpu_job train-s1 "$TRAIN1" "train --seed 1 --workers 16"); fi
    if todo validate; then
        after "${ID[train-s0]}" "${ID[train-s1]}"
        ID[validate]=$(cpu_job validate 02:00:00 "validate --workers 48")
    fi
    if todo fcunet-prepare; then
        after "${ID[checks]}"
        ID[fcunet-prepare]=$(cpu_job fcunet-prepare 01:00:00 "fcunet-prepare --cpus $CPUS")
    fi
    if todo fcunet; then
        after "${ID[checks]}" "${ID[fcunet-prepare]}"
        ID[fcunet]=$(gpu_job fcunet 5400 "fcunet --workers 30")
    fi
    if todo lock; then
        # The limit covers the CPU route of FCU-Net on validation, used only if the GPU port fails its checks.
        after "${ID[validate]}" "${ID[fcunet]}"
        ID[lock]=$(cpu_job lock 04:00:00 "lock --workers 48 --cpus $CPUS")
    fi
    if todo test; then
        after "${ID[lock]}"
        ID[test]=$(gpu_job test 7200 "test --workers 30")
    fi
    if todo final; then
        after "${ID[lock]}" "${ID[test]}"
        ID[final]=$(cpu_job final 08:00:00 "final --workers 48 --cpus $CPUS")
    fi
}

case "$MODE" in
all|preflight)
    need_account
    if [[ -n "$HOURS" && "$MODE" == all ]] && (( ! DRY )); then r3 authorize --gpu-hours "$HOURS"; fi
    PENDING=$(r3 pending)
    if [[ -z "$PENDING" ]]; then echo "all stages are finished; see: bash $HERE/launch_round3.sh status"; exit 0; fi
    read -r CALIBRATION TRAIN0 TRAIN1 <<< "$(r3 limits)"
    if { todo train-s0 && (( TRAIN0 < 1200 )); } || { todo train-s1 && (( TRAIN1 < 1200 )); }; then
        die "too little of the GPU ceiling is left for training; add --gpu-hours H"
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
    no_other_jobs
    mkdir -p "$LOGS"
    KIND=submit
    chain
    for s in $PENDING; do echo "  submitted ${ID[$s]}  $s"; done
    echo "progress: bash $HERE/launch_round3.sh status    logs: $LOGS"
    echo "result:   $PROJECT_DIR/reports/$EXP (written by the last job)"
    ;;
check)
    r3 env
    OMP_NUM_THREADS=2 "$PY" -m pytest -q -m "not slow and not gpu" -p no:cacheprovider "$PROJECT_DIR"/tests/test_round3_*.py
    ;;
smoke)
    if (( DRY )); then echo "smoke runs on this node and submits nothing"; exit 0; fi
    settings=$(r3 make-smoke)
    eval "$settings"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    for step in "checks --workers 8" "fcunet-prepare --cpus 32" "calibrate --device cuda --workers 4" \
        "train --seed 0 --device cuda --workers 6" "train --seed 1 --device cuda --workers 6" "validate --workers 8" \
        "fcunet --device cuda --workers 12" "lock --workers 8" "test --device cuda --workers 12" \
        "final --workers 12 --cpus 16"; do
        echo "== $step"
        # shellcheck disable=SC2086
        r3 $step > /dev/null
    done
    r3 status
    ;;
status)
    r3 status
    squeue --me -h -o "  %i %j %T %M / %l %R" 2>/dev/null | grep ' sfb3-' || true
    ;;
esac
