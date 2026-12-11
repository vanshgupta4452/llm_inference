#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.90}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
exec vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --dtype auto \
  --enable-chunked-prefill \
  --no-enforce-eager \
  $EXTRA_ARGS
