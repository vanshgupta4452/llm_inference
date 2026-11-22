# Project: H100 LLM Inference Benchmark Lab
Goal: compare theory vs measured performance for LLM serving on 1x H100.

## Rules
- Never delete or edit anything in `results/raw/`. Only append new runs.
- Every benchmark script must accept `--model`, `--output-dir`, and write JSON.
- Always log GPU model, driver, CUDA version, engine version, and flags.
- GPU time costs money: test on a 0.5B model first, add `--dry-run` flags.
- Do not start long GPU jobs without asking me.
- All numbers in the report must come from files in `results/` or `calc/`.
- Label projections as projections.

## Stack
Python 3.11+, vLLM, SGLang, PyTorch, pandas, matplotlib, pynvml, pytest.

## Layout
- `calc/` theory calculator + tests
- `models/` model config snapshots
- `scripts/` env/setup/serve/orchestrate/monitor
- `bench/` experiment clients
- `results/raw/` immutable raw JSON/CSV
- `results/plots/` generated plots
- `analysis/` predicted vs measured
- `report/` final report
