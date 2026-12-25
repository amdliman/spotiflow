#!/usr/bin/env bash
# A CPU job of Round 3: runs its steps in order. "tests" is the fast test suite; any other step is
# `python -m bragg_spotiflow.round3 <step>`. Submitted by slurm/launch_round3.sh, which sets resources and dependencies.
#SBATCH --job-name=sfb3-cpu
#SBATCH --no-requeue
#SBATCH --open-mode=append
set -euo pipefail
if [[ -n "${SITE_ENV:-}" && -f "$SITE_ENV" ]]; then source "$SITE_ENV"; fi
: "${SPOTIFLOW_PREFIX:?submit through slurm/launch_round3.sh}" "${BRAGG_SPOTIFLOW_RUNS:?}"
export BRAGG_SPOTIFLOW_RUNS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
unset PYTHONPATH
PY="$SPOTIFLOW_PREFIX/bin/python"
cd "${PROJECT_DIR:?}"

run_tests() {  # temporary folders and synthetic data only; a failure stops the chain before any GPU time is used
    local logs pid t failed=0 pids=()
    logs=$(mktemp -d)
    for t in tests/test_round3_*.py; do
        "$PY" -m pytest -q -m "not slow and not gpu" -p no:cacheprovider "$t" > "$logs/$(basename "$t").log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    tail -n 1 "$logs"/*.log
    if (( failed )); then
        grep -h '^FAILED\|^ERROR\|^E  ' "$logs"/*.log || true
        echo "tests failed; the chain stops here" >&2
        return 1
    fi
}

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is); commit $(git rev-parse HEAD 2>/dev/null || echo none)"
"$PY" -m bragg_spotiflow.round3 env > /dev/null
for step in "$@"; do
    echo "== $(date -Is) $step"
    if [[ "$step" == tests ]]; then
        run_tests
    else
        # shellcheck disable=SC2086
        "$PY" -m bragg_spotiflow.round3 $step
    fi
done
echo "done $(date -Is)"
