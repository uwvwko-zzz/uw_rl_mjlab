#!/usr/bin/env bash
set -euo pipefail
DOG27_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DOG27_PYTHON="${DOG27_PYTHON:-${DOG27_ROOT}/.venv-tpout/bin/python}"
if [[ ! -x "$DOG27_PYTHON" ]]; then
  echo "Python environment missing: $DOG27_PYTHON. See sim2sim/dog27/README.md." >&2
  exit 1
fi
cd "$DOG27_ROOT"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
exec "$DOG27_PYTHON" -m sim2sim.dog27.sim2sim "$@"
