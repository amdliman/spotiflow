#!/usr/bin/env bash
# Single launcher of the Spotiflow Bragg experiment (GPU budget: budget.gpu_hours in configs/experiment.yaml).
#
#   bash slurm/launch.sh all          <- the one command: everything below, chained in Slurm
#   bash slurm/launch.sh MODE [--dry-run] [--here]
#
#   all        here + sbatch: CPU tests on this node (abort on failure), then submits
#                      audit + caches (CPU) -> training (the only GPU job, time limit = the GPU budget)
#                      -> evaluation + report (CPU)
#                      each starting only after the previous one succeeded (afterok; a failure cancels the rest).
#                      Every request is first validated with `sbatch --test-only`; a lone queued audit job is
#                      reused. GPU time is charged to the project's "_g" account.
#                      Watch with `bash slurm/launch.sh status`.
#
# Individual modes:
#   check      here:   interpreter/version report + CPU test suite (no Slurm)
#   audit      sbatch: full data audit, families, split, manifest, A7 fixture parity, train/validation label and
#                      input caches (CPU). --here runs it in the current allocation.
#   train      sbatch: the GPU job alone (calibrate, freeze the update count, train the 12 fits); refuses once a
#                      budget is frozen
#   resume HH:MM:SS    sbatch: continue paused/incomplete fits in a new GPU job of exactly that length (extra GPU
#                      time beyond the budget), then evaluation
#   aggregate  sbatch: evaluation + report alone (CPU; all fits must be complete)
#   report     here:   regenerate REPORT.md and figures from saved outputs
#   status     here:   state of every fit, the frozen budget and the lock
#
# Optional slurm/site.env (see slurm/site.env.example) overrides account, QOS, CPU times and paths; it cannot change
# the GPU budget. Without it the interpreter prefix and runs root come from configs/experiment.yaml and sbatch uses
# your default NERSC account.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="$(dirname "$HERE")"
export SITE_ENV="${SITE_ENV:-$HERE/site.env}"
# shellcheck source=/dev/null
if [[ -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
yaml_value() { sed -n "s/^  $1: *\([^ #]*\).*/\1/p" "$PROJECT_DIR/configs/experiment.yaml" | head -1; }
SPOTIFLOW_PREFIX="${SPOTIFLOW_PREFIX:-$(yaml_value prefix)}"
BRAGG_SPOTIFLOW_RUNS="${BRAGG_SPOTIFLOW_RUNS:-$(yaml_value runs_root)}"
: "${SPOTIFLOW_PREFIX:?no interpreter prefix}" "${BRAGG_SPOTIFLOW_RUNS:?no runs root}"
export SPOTIFLOW_PREFIX BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"

MODE="${1:?usage: slurm/launch.sh MODE [--dry-run] [--here]}"; shift || true
EXTRA=""
if [[ "$MODE" == resume ]]; then
    EXTRA="${1:-}"; shift || true
    [[ "$EXTRA" =~ ^[0-9]{1,2}:[0-9]{2}:[0-9]{2}$ ]] || {
        echo "usage: slurm/launch.sh resume HH:MM:SS  (the extra GPU time you approve)" >&2; exit 2; }
fi
DRY=0; LOCAL=0
for a in "$@"; do
    case "$a" in --dry-run) DRY=1 ;; --here) LOCAL=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac
done
read -r EXP GPU_SECONDS < <("$PY" -c 'from bragg_spotiflow.config import load_config
c = load_config(); print(c["experiment_id"], round(3600 * float(c["budget"]["gpu_hours"])))')
hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }
RUN="$BRAGG_SPOTIFLOW_RUNS/$EXP"
LOGS="$RUN/logs/slurm"
mkdir -p "$LOGS"

# CPU jobs: SBATCH_ACCOUNT, else the user's default NERSC project. GPU jobs: NERSC charges GPU time only to a
# project's "_g" account, so they use GPU_ACCOUNT, else the "_g" account of that project.
need_account() {
    if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then export SBATCH_ACCOUNT; else unset SBATCH_ACCOUNT; fi
    local base="${SBATCH_ACCOUNT:-$(sacctmgr -nP show user "$USER" format=defaultaccount 2>/dev/null || true)}"
    GPU_ACCOUNT="${GPU_ACCOUNT:-${base:+${base%_g}_g}}"
    : "${GPU_ACCOUNT:?cannot determine the GPU account; set GPU_ACCOUNT in slurm/site.env}"
}
PREFLIGHT=0
submit() {  # prints the job id (dry run: a placeholder; preflight: validates with --test-only, creates no job)
    if (( PREFLIGHT )); then
        sbatch --test-only "$@" > /dev/null 2> "$LOGS/preflight.err" || {
            echo "Slurm would reject this request (nothing was submitted):" >&2
            { printf 'sbatch'; printf ' %q' "$@"; echo; } >&2; cat "$LOGS/preflight.err" >&2; return 1; }
        echo "OK"
    elif (( DRY )); then { printf 'sbatch'; printf ' %q' "$@"; echo; } >&2; echo "DRYRUN"
    else sbatch --parsable "$@" | cut -d';' -f1; fi
}
CPU=(-C cpu -q "${CPU_QOS:-shared}" -c "${CPU_CPUS:-128}")
WORKERS_CPU=$(( ${CPU_CPUS:-128} / 2 ))
audit_steps=("audit --full --workers $WORKERS_CPU" "prepare --workers $WORKERS_CPU")

gpu_job() {  # $1 = time limit in seconds, $2 = dependency job id or empty
    local dep=()
    [[ -n "${2:-}" ]] && dep=(--dependency="afterok:$2" --kill-on-invalid-dep=yes)
    submit -A "$GPU_ACCOUNT" -C gpu -q "${GPU_QOS:-shared}" --gpus=1 -c 32 -t "$(hms "$1")" \
        --export=ALL,GPU_SECONDS="$1" "${dep[@]}" -o "$LOGS/%x-%j.out" "$HERE/fit.sbatch"
}
aggregate() {  # $1 = dependency job id or empty
    local dep=()
    [[ -n "${1:-}" ]] && dep=(--dependency="afterok:$1" --kill-on-invalid-dep=yes)
    # Inference runs on CPU threads; decoding and A7 test labels use worker processes.
    submit "${CPU[@]}" -t "${AGG_TIME:-12:00:00}" -J sfb-evaluate --export=ALL,OMP_NUM_THREADS=32 "${dep[@]}" \
        -o "$LOGS/%x-%j.out" "$HERE/job.sbatch" "evaluate --stage all --device cpu --workers 48" report
}

case "$MODE" in
all)
    need_account
    # Never start a second chain or a second budget; a lone queued or running audit job is reused.
    queued=$(squeue --me -h -o "%i %j" | awk '$2 ~ /^sfb-/')
    a=""
    if [[ -n "$queued" ]]; then
        if [[ $(wc -l <<<"$queued") -eq 1 && "$queued" == *" sfb-audit" ]]; then
            a="${queued%% *}"
        else
            echo "sfb-* jobs are already queued or running (squeue --me); wait for them" >&2; exit 2
        fi
    fi
    if [[ -f "$RUN/frozen.json" ]]; then
        echo "$EXP already has a frozen GPU budget; see 'status', then 'resume HH:MM:SS' or 'aggregate'" >&2; exit 2
    fi
    echo "== 1/4 environment + CPU tests on $(hostname) (about 2 min)"
    "$PY" -m bragg_spotiflow env > "$LOGS/env_login.json"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -m pytest -q -m "not slow and not gpu" -p no:cacheprovider \
        "$PROJECT_DIR/tests"
    # Validate every request before submitting any, so a rejected request cannot leave half a chain.
    PREFLIGHT=1
    [[ -n "$a" ]] || submit "${CPU[@]}" -t "${AUDIT_TIME:-03:00:00}" -J sfb-audit -o /dev/null "$HERE/job.sbatch" \
        > /dev/null
    gpu_job "$GPU_SECONDS" "" > /dev/null
    aggregate "" > /dev/null
    PREFLIGHT=0
    echo "== requests accepted by Slurm; GPU account $GPU_ACCOUNT, CPU account ${SBATCH_ACCOUNT:-default}"
    if [[ -n "$a" ]]; then
        echo "== 2/4 reusing the queued audit job $a"
    else
        a=$(submit "${CPU[@]}" -t "${AUDIT_TIME:-03:00:00}" -J sfb-audit -o "$LOGS/%x-%j.out" "$HERE/job.sbatch" \
            "${audit_steps[@]}")
    fi
    g=$(gpu_job "$GPU_SECONDS" "$a")
    e=$(aggregate "$g")
    echo "== submitted: 2/4 audit (CPU) $a -> 3/4 training (GPU, $(hms "$GPU_SECONDS") limit) $g" \
         "-> 4/4 evaluation (CPU) $e"
    echo "   progress: bash slurm/launch.sh status    logs: $LOGS"
    echo "   result:   $PROJECT_DIR/reports/$EXP/REPORT.md (written by the last job)"
    ;;
check)
    "$PY" -m bragg_spotiflow env
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -m pytest -q -m "not slow and not gpu" -p no:cacheprovider \
        "$PROJECT_DIR/tests"
    ;;
audit)
    if (( LOCAL )); then
        bash "$HERE/job.sbatch" "${audit_steps[@]}"
    else
        need_account
        submit "${CPU[@]}" -t "${AUDIT_TIME:-03:00:00}" -J sfb-audit -o "$LOGS/%x-%j.out" "$HERE/job.sbatch" \
            "${audit_steps[@]}"
    fi
    ;;
train)
    need_account
    if [[ -f "$RUN/frozen.json" ]]; then
        echo "$EXP already has a frozen GPU budget; continuing needs 'resume HH:MM:SS'" >&2; exit 2
    fi
    echo "training (GPU): $(gpu_job "$GPU_SECONDS" "")"
    ;;
resume)
    need_account
    if [[ ! -f "$RUN/frozen.json" ]]; then
        echo "no frozen budget: the GPU job never reached its first fit; run 'all' (or 'train') instead" >&2; exit 2
    fi
    "$PY" -m bragg_spotiflow freeze --check
    IFS=: read -r h m s <<<"$EXTRA"
    PREFLIGHT=1
    gpu_job $(( 10#$h * 3600 + 10#$m * 60 + 10#$s )) "" > /dev/null
    aggregate "" > /dev/null
    PREFLIGHT=0
    g=$(gpu_job $(( 10#$h * 3600 + 10#$m * 60 + 10#$s )) "")
    echo "extra GPU job ($EXTRA): $g -> evaluation (CPU): $(aggregate "$g")"
    ;;
aggregate)
    need_account
    echo "evaluation (CPU): $(aggregate "")"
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
