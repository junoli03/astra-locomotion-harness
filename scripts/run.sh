#!/usr/bin/env bash
# Start one API-driven search using the active Isaac Sim Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export ASTRA_MODEL="${ASTRA_MODEL:-gpt-6.3-astra}"
exec "${PYTHON:-python}" -B -u -m astra_locomotion.sim --live "$@"
