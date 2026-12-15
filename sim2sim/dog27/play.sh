#!/usr/bin/env bash
set -euo pipefail
DOG27_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DOG27_PYTHON="${DOG27_PYTHON:-python}"
cd "$DOG27_ROOT"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
exec "$DOG27_PYTHON" -m sim2sim.dog27.locomotion.sim2sim "$@"
