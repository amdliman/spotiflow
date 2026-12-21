#!/usr/bin/env bash
# Build the `spotiflow` environment from uv.lock (exact versions), install this project editable, register the
# Jupyter kernel `spotiflow`, and print the environment report.
#
#   SPOTIFLOW_PREFIX=/pscratch/sd/<user>/0_conda/spotiflow scripts/setup_env.sh
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${SPOTIFLOW_PREFIX:?set SPOTIFLOW_PREFIX (outside the repository, on scratch)}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PSCRATCH/.cache/uv}" UV_PROJECT_ENVIRONMENT="$PREFIX" UV_LINK_MODE=copy
export PYTHONNOUSERSITE=1
unset PYTHONPATH
cd "$PROJECT"
[[ -x "$PREFIX/bin/python" ]] || uv venv --python 3.12.12 "$PREFIX"
uv sync --locked
uv pip check
"$PREFIX/bin/python" -m ipykernel install --user --name spotiflow --display-name "spotiflow" --env PYTHONNOUSERSITE 1
"$PREFIX/bin/python" -m bragg_spotiflow env
