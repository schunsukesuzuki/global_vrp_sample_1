#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.12 .venv-metal
uv pip install --python .venv-metal/bin/python jax-metallib flax optax orbax-checkpoint fastapi uvicorn numpy
uv pip freeze --python .venv-metal/bin/python > metal-resolved.txt
JAX_PLATFORMS="${JAX_PLATFORMS:-mps}" .venv-metal/bin/python -m scripts.metal_smoke
