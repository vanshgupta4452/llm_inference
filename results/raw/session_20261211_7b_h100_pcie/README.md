# Session 20261211 - Qwen/Qwen2.5-7B-Instruct on H100 PCIe (Brev)

- Model: `Qwen/Qwen2.5-7B-Instruct` (HF, revision as served by vLLM 0.11.0 / transformers 4.57.6)
- GPU: NVIDIA H100 PCIe 80GB (81559 MiB), driver 570.195.03, CUDA 12.8, power limit 350W
- Host: Brev `lesser-beige-puffin` (`brev-a2g64ibltv`, shadeform)
- Engine: vLLM 0.11.0, torch 2.8.0+cu128 (cu130 incompatible with driver 570.195.03), Python 3.10.12
- Server cmd: `vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto --enable-chunked-prefill --enforce-eager`
- Date (UTC): 2026-12-11

## What was run
- Prefill sweep: lengths 512/1024/2048/4096/8192/16000/20000, warmup=2, repeats=5, max_tokens=1, temp=0. MFU computed with `models/qwen2.5-7b.json` and `--peak-tflops 756` (H100 PCIe bf16 reference used for this run).
- Decode sweep: contexts 1024/8192/16384, batches 1/2/4/8/16, warmup=2, repeats=5, max_tokens=128, `ignore_eos=true`, `min_tokens=128`, temp=0.
- No KV-capacity boundary, no SGLang, no prefix/chunked A/B, no load test, no quantization in this pass.

## Key results (means)
Prefill (server prompt tokens = target+29 chat-template):
- 512: TTFT 38.1ms (p50 35.8ms, p99 47.2ms), MFU 0.292
- 1024: TTFT 53.0ms, MFU 0.406
- 2048: TTFT 90.3ms, MFU 0.476
- 4096: TTFT 170.2ms, MFU 0.515
- 8192: TTFT 362.3ms, MFU 0.507
- 16000: TTFT 752.3ms, MFU 0.520
- 20000: TTFT 1008.1ms, MFU 0.506

Decode (aggregate tokens/s; approx ITL = decode_time/completion_tokens, not true per-token TPOT; all requests returned 128 tokens):
- ctx 1024:  b1  89.6 tok/s, 10.92ms ITL, TTFT 30ms
- ctx 1024:  b2 179.8 tok/s, 10.85ms ITL
- ctx 1024:  b4 349.3 tok/s, 10.97ms ITL
- ctx 1024:  b8 667.6 tok/s, 11.27ms ITL
- ctx 1024: b16 1225.9 tok/s, 11.83ms ITL
- ctx 8192:  b1  87.7 tok/s, 10.97ms ITL
- ctx 8192:  b2 171.4 tok/s, 11.08ms ITL
- ctx 8192:  b4 325.6 tok/s, 11.36ms ITL
- ctx 8192:  b8 595.9 tok/s, 12.35ms ITL
- ctx 8192: b16 1008.5 tok/s, 13.96ms ITL
- ctx 16384: b1  55.8 tok/s, 11.28ms ITL (TTFT 849ms outlier)
- ctx 16384: b2 162.8 tok/s, 11.51ms ITL
- ctx 16384: b4 301.5 tok/s, 11.89ms ITL
- ctx 16384: b8 517.4 tok/s, 13.64ms ITL
- ctx 16384: b16 820.0 tok/s, 16.16ms ITL

## Notes / caveats
- MFU uses peak_tflops=756 (H100 PCIe bf16) as configured for this machine; prior session used SXM peak assumption. Compare only within same peak assumption.
- decode_itl_s_approx is aggregate (decode wall / completion tokens), not per-token streaming ITL.
- gpu_monitor failed on GPU (`pynvml` missing in vllm venv) so no GPU CSV; `/metrics` snapshot saved post-run (no preemptions observed).
- Prefix caching/chunked prefill server defaults not A/B tested here; server used `--enable-chunked-prefill --enforce-eager`.
- All raw JSON/logs in this folder are source of truth.
