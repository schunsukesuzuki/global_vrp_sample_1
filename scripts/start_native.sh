#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
requested="${GRAPH_BACKEND:-mlx}"
checkpoint="${CHECKPOINT_DIR:-$PWD/artifacts}"
if [[ "${JAX_PLATFORMS:-}" == mps ]]; then echo 'JAX MPS is not supported in v0.7.2; unset JAX_PLATFORMS and use GRAPH_BACKEND=mlx.' >&2; exit 2; fi
set -a; source .env; set +a
export GRAPH_BACKEND="$requested" CHECKPOINT_DIR="$checkpoint" JAX_PLATFORMS=cpu
export GRAPH_JAX_PYTHON="$PWD/.venv-metal/bin/python"
case "$requested" in
 mlx) python=.venv-mlx-graph/bin/python;;
 jax-cpu) python=.venv-metal/bin/python;;
 *) echo 'Expected GRAPH_BACKEND=mlx or jax-cpu' >&2; exit 2;;
esac
"$python" -c 'from worker.graph_backend import info; print(info(),flush=True)'
exec "$python" -m uvicorn worker.main:app --host 0.0.0.0 --port 8100
