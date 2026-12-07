#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
case "${1:-llm}" in
 llm) exec .venv-mlx/bin/mlx-openai-server launch --model-path "$LLM_MODEL" --model-type lm --host 0.0.0.0 --port 8081 --context-length 16384 --decode-concurrency 1 --prompt-concurrency 1;;
 vlm) exec .venv-mlx/bin/mlx-openai-server launch --model-path "$VLM_MODEL" --model-type multimodal --host 0.0.0.0 --port 8082 --context-length 8192 --decode-concurrency 1 --prompt-concurrency 1;;
 *) echo 'usage: scripts/start_mlx.sh llm|vlm'; exit 2;;
esac
