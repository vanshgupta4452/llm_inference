# H100 LLM Inference Benchmark Lab

Validate LLM serving theory against real measurements on 1x NVIDIA H100 80GB, then project to 1T-parameter models. Engines: **vLLM** and **SGLang**.

## What's implemented
- `calc/`: theory calculator + CLI + pytest (weights/KV/FLOPs/TTFT/TPOT/ridge, single-GPU and idealized multi-GPU projection).
- `bench/`: prefill sweep (TTFT, server prompt tokens, optional MFU), concurrent decode sweep (aggregate TPS, approx ITL), KV capacity/concurrency, load test, prefix cache, chunked prefill interference, quantization comparison orchestrator.
- `scripts/`: vLLM/SGLang serve, bounded `run_sweep.py --smoke --dry-run`, server info capture, `run_all_experiments.sh`.
- `analysis/`: CSV summary, plots, predictions-vs-measured join.
- `results/predictions.csv`, `COST_LOG.md`, smoke guide.

## Key safety/correctness rules
- Never edit `results/raw/`; append only.
- Use `--smoke --dry-run` before paid GPU runs; start with tiny model.
- Verify `prompt_tokens_server` vs target (chat template adds tokens).
- `decode_itl_s_approx` is estimate (`decode_time/completion_tokens`), not true per-token ITL/TPOT.
- Multi-GPU/1T numbers are **projections** (no comm overhead unless calibrated).

## Quick CPU prep
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest calc/tests -q
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model dummy --smoke --dry-run --output-dir /tmp/smoke
```

## GPU smoke
See `scripts/smoke_test.md`. Record `--server-cmd`, env, engine version. Check server-reported usage fields before long 20k sweeps.
