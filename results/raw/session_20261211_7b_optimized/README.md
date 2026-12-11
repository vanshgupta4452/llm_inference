# Qwen/Qwen2.5-7B-Instruct optimization (H100 PCIe, Brev)

## Setup
- GPU: NVIDIA H100 PCIe 80GB (81559 MiB), driver 570.195.03, CUDA 12.8, 350W
- vLLM 0.11.0, torch 2.8.0+cu128, Python 3.10.12
- Prompt: 1200-word ML+RL essay request (same for all), warmup=1, repeats=3 (1024) / 2 (2048)

## Baseline (existing running config)
- Server: `vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 32768 --dtype auto --enforce-eager`
- 1024 max_tokens: TTFT mean 24.47ms (p50 23.69ms), decode 94.64 tok/s (p50 94.67), wall 94.43 tok/s, total 10.84s

## Optimized
- Server: `vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.92 --dtype auto --enable-chunked-prefill` (no `--enforce-eager`)
- 1024 max_tokens: TTFT mean 25.38ms (p50 25.21ms), decode 103.08 tok/s (p50 103.11), wall 102.82 tok/s, total 9.96s
- 2048 max_tokens request (model stopped at 1267): decode 102.87 tok/s, wall 102.67 tok/s, total 12.34s

## Delta (1024 tokens)
- Decode throughput: +8.9% (94.64 -> 103.08 tok/s)
- Total time: -8.2% (10.84s -> 9.96s)
- TTFT: +0.9ms mean (within noise; small prompt)

## Notes
- Removing `--enforce-eager` enabled compiled execution and improved steady decode throughput; chunked prefill kept enabled.
- On this stack, 0.5B non-eager attempt crashed with `torch.AcceleratorError: CUDA error: an illegal instruction was encountered` (see 0.5B optimization log) — 7B non-eager succeeded.
- GPU left idle after tests.
