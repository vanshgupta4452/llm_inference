# Session State

## Current status (2026-12-11)

- Real H100 PCIe measurements are available for Qwen2.5 0.5B, 7B, and 14B; reports are in `report/final_3model_report/` and publication-safe JSON artifacts are in `results/public/`.
- The 7B baseline/optimized comparison measured 94.64/103.08 generated tokens per second in the recorded single-request run. See the report for sample sizes and caveats.
- This checkout has uncommitted open-source preparation and benchmark work on `main`. Review `git status` before committing; do not assume the report branch named in older notes exists.
- Existing raw result files are retained. New benchmark sessions should use new directories.

The notes below describe the project state as of 2026-11-22 and are kept as historical context.

## Completed
- Read project plan from `H100 LLM Inference Benchmark Lab Full Project Plan.docx`.
- Cloned/pushed repo scaffold to `git@github.com:vanshgupta4452/llm_inference.git`.
- Implemented theory calculator (`calc/`) with 7 passing pytest tests, including 1T single-GPU/25-GPU idealized checks.
- Implemented benchmark harness: prefill, concurrent decode, KV capacity, load, prefix cache, chunked prefill, quant compare orchestrator.
- Added metadata/correctness: server-reported prompt/completion tokens, prompt mismatch, `server_cmd`, engine/env/git capture, dry-run/smoke mode, MFU optional in prefill.
- Added analysis: CSV summary, plots, pred-vs-measured join.
- Added `GPU_RUN_PLAN.md`, `TOMORROW_GPU_HANDOFF.md`, smoke guide, cost/report templates.
- Fixed review findings across multiple passes (tokenization, concurrency, dry-run, ITL labeling, 1T calc, dtype peak, server metadata).

## Not done / blocked
- No real GPU run yet (Brev install/registration failed here due network; no local `nvidia-smi`).
- No measured `results/raw/` data.
- True per-token ITL not measured (approx only).
- Quality checks for quantization manual.
- vLLM/SGLang `usage`/version behavior must be validated on target installs.

## Git
- Branch: `main`, clean after this commit.
- Remote: `origin git@github.com:vanshgupta4452/llm_inference.git`

## User intent for tomorrow
- Start GPU instance, give SSH command; agent connects, clones/runs bounded tests, records artifacts per `GPU_RUN_PLAN.md`.
