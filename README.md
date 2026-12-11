# LLM Inference Benchmark Lab

Benchmark and optimize LLM inference on real GPUs (vLLM), with reproducible artifacts.

This repository contains:
- a small benchmark harness (`bench/`, `scripts/`)
- theory calculators (`calc/`)
- real measured results for 3 Qwen2.5 Instruct models on 1x NVIDIA H100 PCIe 80GB

> Scope note: this is an inference benchmarking/ops repo, not a model-training repo.

## Measured results (real GPU)

**Hardware (Brev/shadeform):** 1x NVIDIA H100 PCIe 80GB (81559 MiB), driver 570.195.03, CUDA 12.8, 350W power limit  
**Stack:** vLLM 0.11.0, torch 2.8.0+cu128, transformers 4.57.6, Python 3.10.12  
**Date:** 2026-12-11  
**Prompt (latency A/B):** “Write a detailed practical explanation of machine learning and reinforcement learning...” (chat template applied), `temperature=0`

| Model | Config | TTFT mean | Decode tok/s | Wall tok/s | Time / 1024 tok | Notes |
|---|---|---:|---:|---:|---:|---|
| Qwen/Qwen2.5-0.5B-Instruct | `--enforce-eager`, smoke | 36.6ms* | 106.9 (agg, B=1, 32 tok) | n/a | n/a | non-eager crashed on this stack |
| Qwen/Qwen2.5-7B-Instruct | baseline `--enforce-eager` | 24.5 ms | 94.64 | 94.43 | 10.84 s | 1024 tok, n=3 |
| Qwen/Qwen2.5-7B-Instruct | **optimized** (no eager + chunked prefill) | 25.4 ms | **103.08** | **102.82** | **9.96 s** | **+8.9% tok/s, -8.2% time** |
| Qwen/Qwen2.5-14B-Instruct | optimized (no eager + chunked prefill) | 32.5 ms | 55.28 | 55.18 | 18.56 s | larger model, ~1.87x slower than 7B |

\*0.5B TTFT shows cold-start outlier in smoke (see report).

**7B prefill (baseline eager, warmup=2, n=5):** TTFT 38ms@541 tok → 1008ms@20029 tok; MFU peaks ~0.52 (H100 PCIe BF16 ref 756 TFLOPS).  
**7B decode (fixed 128 tok, ignore_eos, n=5):** aggregate throughput scales with batch (ctx1024 B1/B16: 89.6/1225.9 tok/s), per-stream tok/s/ITL degrades with context+batch (ctx16384 B16: 51.3 tok/s/stream, 16.2ms ITL approx).

Full details:
- [`report/final_3model_report/README.md`](report/final_3model_report/README.md) (summary)
- [`report/final_3model_report/7b.md`](report/final_3model_report/7b.md), [`14b.md`](report/final_3model_report/14b.md), [`0.5b.md`](report/final_3model_report/0.5b.md)
- [`report/final_3model_report/consolidated_metrics.csv`](report/final_3model_report/consolidated_metrics.csv) (31-row machine-readable)

Publication-safe JSON artifacts: [`results/public/`](results/public/). They retain timings, token counts, settings, and environment metadata while omitting generated response text. The original raw runs remain local under `results/raw/`.

The published JSON artifacts are sanitized copies of the original runs. Regenerate them with `scripts/sanitize_artifacts.py`; the script never modifies files under `results/raw/`. Host logs and process ID files are excluded because they are machine-specific and not needed to reproduce the measurements.

## What we optimized (and what didn’t)

| Change | Effect |
|---|---|
| Remove `--enforce-eager` (enable CUDA graph/compile path) | **+8.9% decode throughput on 7B** (94.64 -> 103.08 tok/s) |
| `--enable-chunked-prefill` | Enabled in optimized runs (good for mixed workloads; not isolated A/B) |
| Right-size `--max-model-len` (8192 for test) | Less KV reservation / safer memory footprint |
| `--gpu-memory-utilization 0.92` | More KV cache headroom (use cautiously) |
| Pin **torch 2.8.0+cu128 + vllm 0.11.0** for driver 570/CUDA 12.8 | Required. `vllm` default pulled torch cu130 and failed on this driver |
| Remove `--enforce-eager` for 0.5B on this stack | **Did not work**: `CUDA error: illegal instruction` / EngineCore dead (kept eager) |

## Quickstart (GPU)

### 1) Install (CUDA 12.8 / driver 570-class)
```bash
git clone https://github.com/vanshgupta4452/llm_inference.git
cd llm_inference
python3 -m venv .venv_vllm_cu128
source .venv_vllm_cu128/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
python -m pip install -r requirements-gpu.txt
```

### 2) Start a model (vLLM)
```bash
source .venv_vllm_cu128/bin/activate
# 7B (recommended for throughput on 1x H100 PCIe)
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --dtype auto --enable-chunked-prefill
```
14B (larger, slower):
```bash
vllm serve Qwen/Qwen2.5-14B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --dtype auto --enable-chunked-prefill
```

### 3) Send a request
```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Explain ML vs RL briefly."}],"max_tokens":256,"temperature":0}'
```

### 4) Run the latency benchmark
```bash
source .venv_vllm_cu128/bin/activate
PYTHONPATH=. python bench/latency_bench.py \
  --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-7B-Instruct \
  --label my_run --max-tokens 1024 --warmup 1 --repeats 3 \
  --output-dir results/raw/my_session
```

## Reproduce the measured sweeps
```bash
# prefill TTFT/MFU
PYTHONPATH=. python bench/prefill_sweep.py --model Qwen/Qwen2.5-7B-Instruct \
  --base-url http://127.0.0.1:8000 --lengths 512 1024 2048 4096 8192 16000 20000 \
  --max-tokens 1 --repeats 5 --warmup 2 --temperature 0 --peak-tflops 756 \
  --output-dir results/raw/my_session

# decode throughput/ITL (fixed length)
PYTHONPATH=. python bench/decode_sweep.py --model Qwen/Qwen2.5-7B-Instruct \
  --base-url http://127.0.0.1:8000 --contexts 1024 8192 16384 --batches 1 2 4 8 16 \
  --max-tokens 128 --repeats 5 --warmup 2 --temperature 0 --ignore-eos --min-tokens 128 \
  --output-dir results/raw/my_session
```

## CPU-only (theory/tests, no GPU)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest calc/tests -q
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model dummy --smoke --dry-run --output-dir /tmp/smoke
```

## Repo layout
```text
bench/      # prefill/decode/latency/load/prefix/quant benches (OpenAI-compatible)
scripts/    # serve helpers, env setup, smoke runner
calc/       # theory calculator + tests
analysis/   # summarize/plot/pred-vs-measured
results/    # predictions + raw measured artifacts (append-only)
report/     # reports (incl. final 3-model H100 report)
models/     # model JSON configs
```

## Notes / caveats
- `decode_itl_s_approx` is an estimate (`decode_time/completion_tokens`), not true per-token TPOT.
- TTFT includes HTTP+queue overhead.
- MFU uses a dense BF16 reference TFLOP number (`--peak-tflops`); interpret as estimate.
- Multi-GPU/1T numbers in `calc/` are projections unless calibrated with real runs.
- **Do not commit secrets**; HF tokens should be passed via env (`HF_TOKEN`).

## Safety / ops
- Check GPU memory before starting another model (`nvidia-smi`). Only one large model at a time on 1x80GB.
- Stop server: `pkill -f "vllm serve"`
- Raw artifacts: keep `results/raw/` append-only.

## Contributing

Bug reports, corrections to benchmark methodology, and improvements to reproducibility are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Please do not add credentials, private model data, or unredacted host logs.

## Citation

See [CITATION.cff](CITATION.cff) for citation metadata.

## Security

Please report security issues privately as described in [SECURITY.md](SECURITY.md).

## License
MIT (see `LICENSE`).
