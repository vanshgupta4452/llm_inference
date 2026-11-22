#!/usr/bin/env bash
set -euo pipefail
# Usage: ENGINE=vllm MODEL=... BASE_URL=... OUT=results/raw bash scripts/run_all_experiments.sh
ENGINE="${ENGINE:-vllm}"
MODEL="${MODEL:?set MODEL}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
OUT="${OUT:-results/raw}"
TOKENIZER="${TOKENIZER:-$MODEL}"
SERVER_CMD="${SERVER_CMD:-}"

COMMON=(--engine "$ENGINE" --model "$MODEL" --tokenizer "$TOKENIZER" --base-url "$BASE_URL" --output-dir "$OUT")
if [[ -n "$SERVER_CMD" ]]; then COMMON+=(--server-cmd "$SERVER_CMD"); fi

PYTHONPATH=. python scripts/run_sweep.py "${COMMON[@]}"
PYTHONPATH=. python bench/kv_capacity.py "${COMMON[@]}" --target-prompt-tokens 20000 --concurrencies 1,2,4,8 --max-tokens 16
PYTHONPATH=. python bench/prefix_cache.py "${COMMON[@]}" --prefix-tokens 4096 --requests 20 --max-tokens 8
PYTHONPATH=. python bench/load_test.py "${COMMON[@]}" --rates 0.5,1,2,4 --duration-s 60 --prompt-tokens 512 --max-tokens 128
# Chunked prefill/interference is engine-setting dependent; run manually after toggling server flags.
PYTHONPATH=. python analysis/analyze.py --raw-dir "$OUT" --out results/plots/summary.csv
PYTHONPATH=. python analysis/plots.py --raw-dir "$OUT" --out-dir results/plots
PYTHONPATH=. python analysis/pred_vs_measured.py --summary results/plots/summary.csv --out results/plots/pred_vs_measured.csv
