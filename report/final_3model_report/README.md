# Final 3-Model Benchmark & Optimization Report (H100 PCIe)

Date: 2026-12-11  
The report is included in this repository's report bundle.
GPU instance: Brev `lesser-beige-puffin` (`brev-a2g64ibltv`, NVIDIA H100 PCIe 80GB, 81559 MiB, driver 570.195.03, CUDA 12.8, power limit 350W, Python 3.10.12)

## Models covered
1. **Qwen/Qwen2.5-0.5B-Instruct** (small baseline/smoke)
2. **Qwen/Qwen2.5-7B-Instruct** (main baseline + optimized)
3. **Qwen/Qwen2.5-14B-Instruct** (larger model deployed)

## What was done
- Built/used existing benchmark harness (`bench/`, `scripts/`, `calc/`, `analysis/`) and added measurement controls: `--warmup`, `--ignore-eos`, `--min-tokens`, `--temperature`, unique decode seeds, `gpu_monitor --append`, and a latency benchmark (`bench/latency_bench.py`).
- Fixed env mismatch on GPU: vllm 0.31.0 pulled torch cu130 incompatible with driver 570 (CUDA 12.8). Used working stack: **vLLM 0.11.0 + torch 2.8.0+cu128 + transformers 4.57.6** (`.venv_vllm_cu128`).
- Ran 0.5B smoke (real server) and captured artifacts.
- Ran 7B controlled baseline sweep (prefill+decode) and 7B optimization A/B.
- Deployed 14B (larger than 7B) and measured latency/throughput.
- Publication-safe JSON artifacts are in `results/public/`; they retain measurements and settings while omitting generated response text. Original runs remain local under `results/raw/`. Machine server logs and PID files are excluded from publication. Run artifacts are also available on the model-named branches.

## Executive comparison (single-request latency benchmark, same ML/RL prompt)
| Model | Config | TTFT mean (ms) | Decode tok/s mean | Wall tok/s mean | Total s (1024 tok) | Completion tokens |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | eager, smoke (ctx1024, batch1, 32 tok) | n/a (see smoke) | 106.94 agg* | n/a | n/a | 32 |
| 7B | baseline eager (`--enforce-eager`) | 24.47 | 94.64 | 94.43 | 10.84 | 1024 |
| 7B | optimized (no eager, chunked prefill) | 25.38 | **103.08** | **102.82** | **9.96** | 1024 |
| 14B | optimized (no eager, chunked prefill) | 32.53 | 55.28 | 55.18 | 18.56 | 1024 |

\*0.5B smoke used short 32-token decode batches; see `0.5b.md` for full numbers. 7B optimized gain vs baseline: **+8.9% decode tok/s, -8.2% total time**. 14B is ~1.87x slower than 7B optimized (larger model).

## Files
- `0.5b.md` — Qwen2.5-0.5B-Instruct full data
- `7b.md` — Qwen2.5-7B-Instruct full data (baseline sweep + optimization A/B)
- `14b.md` — Qwen2.5-14B-Instruct full data
- `optimization_and_commands.md` — exact commands/configs/optimizations/repro

Published artifacts referenced are under `results/public/` and on model-named branches.
