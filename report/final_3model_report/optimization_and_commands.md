# Optimization & Reproduction Commands

## 1) Environment (GPU)
```bash
cd ~/llm_inference
python3 -m venv .venv_vllm_cu128
source .venv_vllm_cu128/bin/activate
python -m pip install --upgrade pip
# torch cu128 (compatible with driver 570.195.03 / CUDA 12.8)
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
python -m pip install vllm==0.11.0 transformers==4.57.6 requests pynvml
```

Why: default vllm install pulled torch cu130 and failed with `RuntimeError: The NVIDIA driver on your system is too old (found version 12080)`.

## 2) 0.5B smoke (safe)
```bash
source .venv_vllm_cu128/bin/activate
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.80 --dtype auto --enforce-eager
# dry-run/check, then:
PYTHONPATH=. python bench/prefill_sweep.py --model Qwen/Qwen2.5-0.5B-Instruct --base-url http://127.0.0.1:8000 --lengths 512 2048 --max-tokens 1 --repeats 2 --output-dir results/raw/<session>/smoke_0_5b_real
PYTHONPATH=. python bench/decode_sweep.py --model Qwen/Qwen2.5-0.5B-Instruct --base-url http://127.0.0.1:8000 --contexts 1024 --batches 1 2 4 --max-tokens 32 --repeats 1 --output-dir results/raw/<session>/smoke_0_5b_real
```

## 3) 7B baseline (controlled)
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto \
  --enable-chunked-prefill --enforce-eager

PYTHONPATH=. python bench/prefill_sweep.py --model Qwen/Qwen2.5-7B-Instruct --base-url http://127.0.0.1:8000 \
  --lengths 512 1024 2048 4096 8192 16000 20000 --max-tokens 1 --repeats 5 --warmup 2 --temperature 0 \
  --peak-tflops 756 --output-dir results/raw/<session>

PYTHONPATH=. python bench/decode_sweep.py --model Qwen/Qwen2.5-7B-Instruct --base-url http://127.0.0.1:8000 \
  --contexts 1024 8192 16384 --batches 1 2 4 8 16 --max-tokens 128 --repeats 5 --warmup 2 \
  --temperature 0 --ignore-eos --min-tokens 128 --output-dir results/raw/<session>
```

## 4) 7B optimized A/B (the +8.9% gain)
Baseline:
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --dtype auto --enforce-eager
PYTHONPATH=. python bench/latency_bench.py --model Qwen/Qwen2.5-7B-Instruct --base-url http://127.0.0.1:8000 \
  --label baseline_eager --max-tokens 1024 --repeats 3 --warmup 1 --output-dir results/raw/<session>
```
Optimized:
```bash
pkill -9 -f vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --dtype auto --enable-chunked-prefill
PYTHONPATH=. python bench/latency_bench.py --model Qwen/Qwen2.5-7B-Instruct --base-url http://127.0.0.1:8000 \
  --label optimized_no_eager_chunked --max-tokens 1024 --repeats 3 --warmup 1 --output-dir results/raw/<session>
```

## 5) 14B deploy
```bash
pkill -9 -f vllm
vllm serve Qwen/Qwen2.5-14B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --dtype auto --enable-chunked-prefill
PYTHONPATH=. python bench/latency_bench.py --model Qwen/Qwen2.5-14B-Instruct --base-url http://127.0.0.1:8000 \
  --label optimized_no_eager_chunked --max-tokens 1024 --repeats 3 --warmup 1 --output-dir results/raw/<session>
```

## 6) Optimizations summary (what mattered)
| Optimization | 7B effect | 0.5B effect | 14B effect |
|---|---|---|---|
| Remove `--enforce-eager` (CUDA graph/compile path) | **+8.9% tok/s** (94.64->103.08) | **CRASH** (CUDA illegal instruction on this stack) | Used; stable |
| `--enable-chunked-prefill` | Enabled (good practice; A/B not isolated) | N/A | Enabled |
| Right-size `--max-model-len` (8192 for test) | Less KV reservation / safer memory | 4096 used | 8192 used |
| `--gpu-memory-utilization 0.92` | More KV cache room | 0.80 used | 0.92 used (but only 1 model at a time) |
| Warmup + fixed-length decode (`ignore_eos`, `min_tokens`) | Fair measurement | n/a | n/a |
| torch cu128 + vllm 0.11.0 pin | Required for driver 570 | Required | Required |

## 7) Monitoring
```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l 2
curl -s http://127.0.0.1:8000/metrics | egrep 'num_requests|kv_cache|prefix_cache'
```

## 8) Stop / cleanup
```bash
pkill -9 -f vllm
# delete Brev instance when done
brev delete lesser-beige-puffin
```
