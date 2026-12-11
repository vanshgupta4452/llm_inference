# Session State (2026-12-11)

## Completed
- Read project plan from `H100 LLM Inference Benchmark Lab Full Project Plan.docx`.
- Cloned/pushed repo scaffold to `git@github.com:vanshgupta4452/llm_inference.git`.
- Implemented theory calculator (`calc/`) with 7 passing pytest tests, including 1T single-GPU/25-GPU idealized checks.
- Implemented benchmark harness: prefill, concurrent decode, KV capacity, load, prefix cache, chunked prefill, quant compare orchestrator.
- Added metadata/correctness: server-reported prompt/completion tokens, prompt mismatch, `server_cmd`, engine/env/git capture, dry-run/smoke mode, MFU optional in prefill.
- Added analysis: CSV summary, plots, pred-vs-measured join.
- Added `GPU_RUN_PLAN.md`, `GPU_RUN_PLAN_NEXT.md`, `TOMORROW_GPU_HANDOFF.md`, smoke guide, cost/report templates.
- Real GPU sessions executed (Brev):
  - `session_20261125T125305Z` (H100 PCIe, Brev): vLLM 0.11.0+torch2.8 cu128, Qwen2.5-0.5B smoke (prefill 512/1024/1536). Cost TBD; artifacts downloaded (see `COST_LOG.md`).
  - `session_20261125T142000Z` (H100 80GB, vLLM 0.34.0, Qwen/Qwen2.5-7B-Instruct): 6-point prefill (512-16000 target) + decode (1k/8k ctx, batch 1/2/4/8), 78 timed requests, 1102 GPU samples. Raw artifacts in `results/raw/session_20261125T142000Z/` (local; gitignored) + tarball `/home/vansh/llm_results/session_20261125T142000Z_8b.tar.gz`.
- Analysis/report written: `report/REPORT.md`, `report/H100_SESSION_20261125_ANALYSIS.md`; Qwen2.5-7B config snapshot `models/qwen2.5-7b.json`; Qwen prediction row added to `results/predictions.csv`.
- Offline validations from existing artifacts: KV calc vs vLLM startup capacity 1.35% gap; MFU ~61-63% for >=4k prefill (SXM peak assumption; confirm via `nvidia-smi -q`); SXM evidence recorded (power/bandwidth/HBM3) but prior session metadata ambiguous.
- 2026-12-11: Brev GPU access confirmed (`brev exec lesser-beige-puffin` -> H100 PCIe 81559 MiB, driver 570.195.03, CUDA 12.8, Python 3.10.12). Branch `gpu-deploy` created/pushed for remaining work.

## Not done / blocked (research-paper gaps)
- No controlled rerun with measurement fixes (warmup discard, unique decode seeds/cache-off baseline, `ignore_eos`+`min_tokens=128`, deterministic sampling, >=5 repeats+variance, true per-token/chunk ITL, /metrics scrape, windowed GPU stats).
- No 20k prefill point, no 16k/32k decode long-context variant, no batch saturation sweep.
- No KV capacity boundary run (16/32/48/64) with preemption/waiting metrics; no FP8 KV experiment.
- No SGLang parity run (same matrix/rev/settings/effective KV).
- No prefix-cache hit-rate A/B, no chunked-prefill interference A/B (chunked_prefill.py has known injection bug), no load test, no quantization quality eval.
- `pred_vs_measured.csv` prediction columns empty for measured session (join needs model+metric-aware upgrade/regeneration); MFU not computed inside benchmark run.
- `COST_LOG.md` missing $/hr/spend and 8B session actual billing row; session folder name/time mismatch unresolved.
- `results/raw/` is gitignored (artifacts local only); decide publish strategy (LFS/release/external storage).
- Multi-GPU/1T numbers remain projections (no comms calibration).

## Git
- Active branch: `gpu-deploy` (pushed). `main` at `dd74ed2`.
- Remote: `origin git@github.com:vanshgupta4452/llm_inference.git`

## Next action (requires confirmation before long GPU jobs)
- On GPU: install env via `scripts/setup_gpu_env.sh`, run dry-run smoke, then (after confirmation) run bounded 0.5B smoke + controlled 7B baseline with fixed measurement controls; capture/archive artifacts.
