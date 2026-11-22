# H100 LLM Inference Benchmark Lab

Validate LLM serving theory against real measurements on 1x NVIDIA H100 80GB, then project to 1T-parameter models. Engines: **vLLM** and **SGLang**.

## Project Layout

```
calc/        Theory calculator + pytest tests
models/      Model config snapshots and notes
scripts/     Environment, server, monitor, sweep orchestration
bench/       Experiment clients (prefill/decode/KV/concurrency/prefix/chunked/quant)
results/     raw/ immutable JSON/CSV, plots/ generated figures, predictions.csv
analysis/    Predicted vs measured analysis
report/      Final report
COST_LOG.md  GPU session cost log
```

## Quick Start (CPU / prep)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m calc.cli --help
python -m calc.cli --model-config models/llama-3.1-8b.json --dtype bf16 --gpu h100-sxm
```

## GPU Workflow

1. Record environment: GPU SKU, driver, CUDA, vLLM/SGLang versions, flags.
2. Download model weights once to persistent disk.
3. Smoke test scripts on a tiny model (e.g. Qwen2.5-0.5B).
4. Run automated sweep: `python scripts/run_sweep.py --engine vllm --model ... --output-dir results/raw --dry-run`.
5. Never edit `results/raw/`; analysis reads raw data and writes plots/report artifacts.

## Rules

- Write predictions before GPU runs (`results/predictions.csv`).
- Log GPU/driver/CUDA/engine/flags with every result.
- Label 1T numbers as **projections**, not measurements.
- Stop/pause GPU instances when idle.

## Key Experiments

| # | Experiment | Key metric |
|---|---|---|
| 1 | Memory/KV per token | KV bytes/token, capacity |
| 2 | Prefill vs prompt length | TTFT, MFU, 20k-token case |
| 3 | Decode vs batch/context | ITL/TPOT, ridge behavior |
| 4 | KV capacity/concurrency | max concurrent 20k requests |
| 5 | Load test | throughput-latency, P50/P99 |
| 6 | Chunked prefill | interference, chunk size |
| 7 | Prefix caching | TTFT speedup |
| 8 | Quantization | BF16 vs FP8/AWQ, quality |
| 9 | Power | watts, tokens/joule, $/Mtok |
