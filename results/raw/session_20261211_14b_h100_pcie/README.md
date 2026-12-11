# Qwen/Qwen2.5-14B-Instruct (H100 PCIe, Brev)

## Setup
- GPU: NVIDIA H100 PCIe 80GB (81559 MiB), driver 570.195.03, CUDA 12.8, 350W
- vLLM 0.11.0, torch 2.8.0+cu128, Python 3.10.12
- Server: `vllm serve Qwen/Qwen2.5-14B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.92 --dtype auto --enable-chunked-prefill`

## Latency benchmark (same prompt as 7B test, warmup=1)
- 1024 max_tokens, repeats=3: TTFT mean 32.5ms (p50 32.2ms), decode 55.28 tok/s (p50 55.30), wall 55.18 tok/s, total 18.56s, completion 1024
- 2048 max_tokens request (1 run, model stopped at 1076): decode 55.44 tok/s, wall 55.35 tok/s, total 19.44s

## Notes
- 14B is ~1.87x slower than 7B optimized (55.3 vs 103.1 tok/s) on this 1x H100 PCIe, expected (larger weights / memory bandwidth bound at decode).
- Use 7B for max throughput; use 14B for higher quality when latency budget allows.
- GPU can remain serving; stop with `pkill -f "vllm serve"`.
