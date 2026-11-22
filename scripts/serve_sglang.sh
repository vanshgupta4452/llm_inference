#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
PORT="${PORT:-30000}"
CTX="${MAX_MODEL_LEN:-32768}"
MEM_FRAC="${MEM_FRACTION_STATIC:-0.88}"
DTYPE="${DTYPE:-auto}"

echo "Starting SGLang: model=$MODEL port=$PORT ctx=$CTX dtype=$DTYPE"
exec python -m sglang.launch_server \
  --model-path "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --context-length "$CTX" \
  --mem-fraction-static "$MEM_FRAC" \
  --dtype "$DTYPE"
