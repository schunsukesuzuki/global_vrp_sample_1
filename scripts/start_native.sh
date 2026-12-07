#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# .env must be a trusted local file; use a unique token before exposing this port.
set -a; source .env; set +a
export JAX_PLATFORMS="${JAX_PLATFORMS:-mps}"
exec .venv-metal/bin/python -m uvicorn worker.main:app --host 0.0.0.0 --port 8100
