#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Apple Silicon macOS required' >&2; exit 2; }
# Do not alter .venv-metal or the existing LLM/VLM .venv-mlx.
JAX_PLATFORMS=cpu .venv-metal/bin/python -c 'import jax,flax,optax,orbax.checkpoint'
if [[ ! -x .venv-mlx-graph/bin/python ]]; then .venv-metal/bin/python -m venv .venv-mlx-graph; fi
.venv-mlx-graph/bin/python -m pip install 'mlx>=0.25,<1' 'numpy>=1.26,<3' 'fastapi>=0.115,<1' 'uvicorn>=0.34,<1'
.venv-mlx-graph/bin/python -m pip freeze > mlx-graph-resolved.txt
.venv-mlx-graph/bin/python -c 'from worker.mlx_ranker import require_gpu; print(require_gpu())'
