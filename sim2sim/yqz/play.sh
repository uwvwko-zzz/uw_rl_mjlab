#!/usr/bin/env bash
set -euo pipefail
YQZ_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
YQZ_PYTHON="${YQZ_PYTHON:-${YQZ_ROOT}/.venv-tpout/bin/python}"
if [[ ! -x "$YQZ_PYTHON" ]]; then
  echo "Python environment missing: $YQZ_PYTHON. See sim2sim/yqz/README.md." >&2
  exit 1
fi
cd "$YQZ_ROOT"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
exec "$YQZ_PYTHON" -m sim2sim.yqz.sim2sim "$@"
