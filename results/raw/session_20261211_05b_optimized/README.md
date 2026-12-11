# Qwen/Qwen2.5-0.5B-Instruct optimization attempt (H100 PCIe, Brev)

## Setup
- GPU: NVIDIA H100 PCIe 80GB, driver 570.195.03, CUDA 12.8
- vLLM 0.11.0, torch 2.8.0+cu128, Python 3.10.12

## Baseline (known-good)
- `vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.80 --dtype auto --enforce-eager`
- Smoke result (earlier): ctx1024 batch1 agg 106.9 tok/s, TTFT ~cold; small bounded smoke.

## Optimized attempt (FAILED on this stack)
- `vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.80 --dtype auto` (no `--enforce-eager`)
- Server started and passed `/health`, but first real completion requests caused:
  - `torch.AcceleratorError: CUDA error: an illegal instruction was encountered`
  - `vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue`
- Action: killed server, GPU returned idle. No benchmark JSON produced.

## Recommendation
- Keep `--enforce-eager` for 0.5B on this driver/torch/vllm combo.
- For perf: tune `--max-num-seqs`, `--max-num-batched-tokens`, reduce `--max-model-len` to workload need, use FP8 KV only after validation; or upgrade to a vLLM/torch/driver combo validated for non-eager on this GPU.
