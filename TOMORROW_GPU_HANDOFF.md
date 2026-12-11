# GPU Handoff (historical plan, updated 2026-12-11)

The GPU session described below has since been completed. See `report/final_3model_report/README.md` for the measured 0.5B, 7B, and 14B results and `results/raw/` for source artifacts. The setup and safety checklist remains useful for future runs; its original request for a first GPU session is historical.

## Repo
- Repository: `llm_inference`, remote `git@github.com:vanshgupta4452/llm_inference.git`, branch `main`.
- Latest pushed: `409481c` - "Revise GPU run plan: actionable go/no-go, budgets, resume/export checks".
- Working tree should be clean before session.

## What is ready
- **Plan**: `GPU_RUN_PLAN.md` - timed H100 checklist, Go/No-Go gates, budgets, abort/resume/export.
- **Calc**: `calc/core.py`, `calc/cli.py`, `calc/tests/test_core.py` (7 tests pass). Dtype-aware peak TFLOPS, `num_gpus` projection caveat.
- **Bench scripts** (all accept `--model --output-dir --server-cmd`, write JSON):  
  `bench/prefill_sweep.py` (TTFT, server prompt tokens, optional MFU), `bench/decode_sweep.py` (concurrent, aggregate TPS, approx ITL), `bench/kv_capacity.py`, `bench/load_test.py`, `bench/prefix_cache.py`, `bench/chunked_prefill.py`, `bench/quant_compare.py`, `bench/common.py`.
- **Scripts**: `scripts/run_sweep.py --smoke --dry-run`, `scripts/capture_server_info.py`, `scripts/gpu_monitor.py`, `scripts/run_all_experiments.sh`, `scripts/serve_vllm.sh`, `scripts/serve_sglang.sh`, `scripts/smoke_test.md`.
- **Analysis**: `analysis/analyze.py`, `analysis/plots.py`, `analysis/pred_vs_measured.py`.
- **Data/config**: `models/*.json`, `results/predictions.csv`, `COST_LOG.md`, `report/REPORT.md`, `requirements.txt`, `requirements-gpu.txt`, `AGENTS.md`.

## Key correctness rules (do not forget)
- Never edit `results/raw/`; append new session dirs only.
- Verify `prompt_tokens_server` vs target; accept mismatch only if `<=64` or `<=5%` and explained by chat template.
- `decode_itl_s_approx` = `total_decode_time/completion_tokens` - **estimate only**, not true per-token ITL/TPOT. Chunk ITL is proxy.
- Record `server_cmd`, `engine_info.engine_version/raw`, env, git commit, model/tokenizer revision, dtype, context, cache/chunk flags per run.
- 1T/multi-GPU = **projection**, no comm overhead unless calibrated.
- Use persistent disk for `HF_HOME`, venvs, repo; copy tarball off-instance before stop.

## Tomorrow start sequence
1. User provides SSH command, provider/SKU/$/hr, persistent disk path, HF token if gated, model choice, priority (`smoke-only`/`8b-baseline`/`baseline+extras`).
2. Follow `GPU_RUN_PLAN.md` exactly: pre-clone env capture -> clone/setup on persistent disk -> tiny smoke dry-run -> tiny smoke real -> Go/No-Go -> 8B bounded prefill/decode -> optional extras if budget remains.
3. Bounded smoke command:
```bash
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model <tiny-model> --smoke --dry-run --server-cmd "<exact>" --output-dir results/raw/session_<ts>
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model <tiny-model> --smoke --server-cmd "<exact>" --output-dir results/raw/session_<ts>
```
4. Go/No-Go: check per-request `prompt_tokens_server`, `completion_tokens_server`, mismatch threshold, `engine_version`, `server_cmd`, no OOM/errors. If fail, stop and fix.
5. Export before stop: `analysis/analyze.py`, `plots.py`, `pred_vs_measured.py`, tar session, `scp` off-instance, update `COST_LOG.md`, pause instance.

## Known gaps / manual on GPU
- Verify vLLM/SGLang `stream_options.include_usage` support on installed versions; if missing, TPS/ITL unreliable.
- True per-token ITL needs engine-specific token timestamps (not implemented).
- Chunked prefill/prefix/quant require server flag toggles and separate runs; quality checks manual.
- Engine comparison only fair with recorded identical settings matrix.

## Quick local verification
```bash
cd <path-to-repository>
PYTHONPATH=. pytest calc/tests -q
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model dummy --smoke --dry-run --output-dir /tmp/smoke
```
