# H100 LLM Inference Benchmark Lab - Implementation, Test, and Results Report

**Report date:** 2026-11-25  
**Measured session:** `session_20261125T142000Z` (vLLM + `Qwen/Qwen2.5-7B-Instruct`, 1x H100 80GB)  
**Code revision:** `dd74ed245007cec3d97097a3cfc0bc062156e775` (`git_commit.txt`)  
**Raw data location:** `results/raw/session_20261125T142000Z/` (copied from `/home/vansh/llm_results/llm_inference_run/results/raw/` after extracting `session_20261125T142000Z_8b.tar.gz`; `results/raw/` is append-only)

## 1. Executive summary

- A theory calculator, seven benchmark/experiment clients, orchestration/serve scripts, GPU telemetry capture, and analysis scripts were implemented before the GPU session. All code is present in `calc/`, `bench/`, `scripts/`, `analysis/`.
- Local verification passed: `pytest calc/tests -q` → **7 passed**; `scripts/run_sweep.py --smoke --dry-run` wrote JSON without contacting a server.
- On the GPU, a 0.5B smoke run was performed earlier (`COST_LOG.md`); this report analyzes the **8B-tier** session: successful vLLM 0.34.0 server, 6 prefill points (512–16,000 target tokens), 8 decode points (contexts 1,024/8,192 × batches 1/2/4/8), 78 timed requests, and 1,102 GPU telemetry samples.
- Headline measurements: **P50 TTFT 21.7 ms @ 541 server tokens → 477 ms @ 16,029 server tokens** (≈63% MFU at 16k using the verified config and H100-SXM peak); **aggregate decode 162.9 → 1,135.4 tok/s (batch 1→8, context 1,024)**, but this metric includes prefill — decode-only throughput is 168.7 → 164.2 tok/s over the same range; **approximate ITL 5.93–6.53 ms**; peak GPU memory **76,933 MiB (75.1 GiB)**, peak power **621.6 W**, no OOM during the measured sweeps.
- Free validation from existing artifacts: calculated KV capacity `54.15 GiB / 57,344 B ≈ 1,013,936` tokens vs vLLM's reported **1,000,448 tokens** (1.35% gap), and power/bandwidth/HBM3 evidence points to **SXM**, not the PCIe SKU noted for the earlier 0.5B smoke.
- Key caveats: n=3 prefill / n=2 decode make P99 and derived percentages **indicative only**; ITL is an aggregate **estimate**, not true per-token TPOT; 24/60 decode requests stopped before 128 tokens; prefix caching was enabled; no warmup was discarded; `pred_vs_measured.csv` prediction columns remain empty because the run did not pass `--model-config`/`--peak-tflops`; 20k prefill, 20k-context decode, batch-16, SGLang, and optional experiments were not run.

## 2. What has been implemented

| Area | Files | Capability |
|---|---|---|
| Theory calculator | `calc/core.py`, `calc/cli.py`, `calc/README.md` | Dtype-aware weights, KV bytes/token (GQA/MHA/MLA), KV capacity, prefill FLOPs/time, memory-bound decode time, ridge point, single-GPU and idealized multi-GPU projection with explicit projection flag |
| Unit tests | `calc/tests/test_core.py` | 7 tests: 1T dense example (single-GPU and 25-GPU projection), KV reference values, 8B predictions, prefill time/ridge, decode batch-1 ceiling, MLA KV, KV capacity |
| Benchmark clients | `bench/prefill_sweep.py`, `decode_sweep.py`, `kv_capacity.py`, `load_test.py`, `prefix_cache.py`, `chunked_prefill.py`, `quant_compare.py`, `common.py` | TTFT with server token counts and optional MFU; concurrent decode with aggregate tok/s and approximate ITL; KV pressure ramp; open-loop rate sweep; prefix-cache reuse; chunked-prefill interference; quantization variant orchestration; shared env/engine detection and OpenAI-compatible streaming metrics |
| Orchestration | `scripts/run_sweep.py`, `run_all_experiments.sh`, `serve_vllm.sh`, `serve_sglang.sh` | Bounded `--smoke --dry-run` workflow, 0.5B smoke vs full matrices, full experiment chain, engine launch scripts with recorded flags |
| Metadata/telemetry | `scripts/capture_server_info.py`, `scripts/gpu_monitor.py` | Engine/env/GPU/driver/CUDA/git capture; 1 Hz NVML power, clocks, utilization, memory, temperature |
| Analysis | `analysis/analyze.py`, `analysis/plots.py`, `analysis/pred_vs_measured.py` | Raw JSON → `summary.csv`, three plots (TTFT, aggregate TPS, approximate ITL), prediction join |
| Config/docs | `models/*.json` (including `qwen2.5-7b.json` added from the pinned HF config), `results/predictions.csv`, `GPU_RUN_PLAN.md`, `GPU_RUN_PLAN_NEXT.md`, `TOMORROW_GPU_HANDOFF.md`, `SESSION_STATE.md`, `scripts/smoke_test.md`, `AGENTS.md`, `COST_LOG.md` | Model snapshots, plan estimates, go/no-go gates, append-only data policy, cost tracking |

Every benchmark client accepts `--model` and `--output-dir` and writes timestamped JSON; clients also capture `--server-cmd`, engine version, environment, and flags (`bench/common.py`, JSON files in the session folder). **Implementation is not the same as validation:** only `calc/` has automated tests (7 passing). Of the seven benchmark clients, only `prefill_sweep.py` and `decode_sweep.py` have been exercised against a real server; `kv_capacity.py`, `load_test.py`, `prefix_cache.py`, `chunked_prefill.py`, and `quant_compare.py` remain untested on hardware. Results from `chunked_prefill.py` are untrusted until its long-request injection bug is fixed and tested.

## 3. Test and run methodology

1. **Local CPU verification (this machine):** `PYTHONPATH=. pytest calc/tests -q` → 7 passed; `run_sweep.py --engine vllm --model dummy --smoke --dry-run --output-dir /tmp/smoke_verify` wrote three JSON files and made no server calls.
2. **GPU smoke (earlier session):** 0.5B model, 12:53–13:18 UTC, ~0.42 h, recorded in `COST_LOG.md` (cost rate still TBD).
3. **8B-session server:** first `vllm serve` attempt (13:55:38 UTC) failed during `torch.compile`/Triton `gcc` driver compilation (`server_8b.log`, `InductorError: CalledProcessError`); retry (14:06:51 UTC) started successfully, reported `Application startup complete` at 14:08:44, and shut down cleanly at 14:13:36 (`server_8b_retry.log`). Init took 95.18 s including 12.51 s compilation.
4. **Workload:** prefill sweep at 14:11:59 UTC (lengths 512/1024/2048/4096/8192/16000, 3 repeats, `max_tokens=1`) and decode sweep at 14:12:38 UTC (contexts 1024/8192, batches 1/2/4/8, 2 repeats, `max_tokens=128`). Total: 18 prefill + 60 decode requests. There was **no warmup discard**, prefix caching was enabled, prefill repeats used unique prompts (`seed=length*1000+repeat`) while decode repeats shared a prompt (`seed=context`), and no `ignore_eos`/`min_tokens` control was set.
5. **Export:** `analysis/analyze.py`, `plots.py`, `pred_vs_measured.py` produced `summary.csv`, `pred_vs_measured.csv`, and `plots/{prefill_ttft,decode_tps,decode_itl_approx}.png` inside the session directory.

### Environment actually recorded

| Item | Value (source: `server_info_*.json`, `server_8b_retry.log`, `gpu_8b.csv`) |
|---|---|
| GPU | NVIDIA H100 80GB HBM3, 85,521 MiB total. Evidence points to **SXM**: peak 621.6 W exceeds the ~350 W PCIe cap, implied ≈2.6 TB/s exceeds the 2.0 TB/s PCIe reference, and HBM3 is the SXM variant. The "PCIe" string in `COST_LOG.md` refers to the earlier 0.5B session; direct `nvidia-smi -q` capture is still a next step. |
| Driver / CUDA | 580.196.07 / CUDA 13.0 |
| Python / OS | 3.12.3 / Linux 6.11.0-1016-nvidia x86_64 |
| Engine | vLLM 0.34.0 (`/version`), OpenAI-compatible API on 127.0.0.1:8000 |
| Model | `Qwen/Qwen2.5-7B-Instruct`, bf16, TP=1, `enforce_eager=False` |
| Server flags | `--max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto --kv-cache-dtype auto --enable-prefix-caching --enable-chunked-prefill` |
| KV cache | 54.15 GiB available, 1,000,448 tokens, max concurrency 30.53× at 32k tokens/request |
| Git commit | `dd74ed2` |

Token accounting check: server-reported prompt tokens were always target + 29 (chat-template overhead), e.g. 541 vs 512 and 16,029 vs 16,000 — within the plan's `<=64` / `<=5%` tolerance. `usage` (prompt/completion tokens) was present on every sample, so TPS/ITL numbers are based on server token counts.

## 4. Results

### 4.1 Prefill TTFT (single request, `max_tokens=1`, 3 repeats)

| Target tokens | Server tokens | P50 TTFT | P99 TTFT | Approx ms/server-token |
|---:|---:|---:|---:|---:|
| 512 | 541 | 21.7 ms | 34.0 ms | 0.0402 |
| 1,024 | 1,053 | 31.9 ms | 36.1 ms | 0.0303 |
| 2,048 | 2,077 | 56.3 ms | 58.4 ms | 0.0271 |
| 4,096 | 4,125 | 109.5 ms | 111.2 ms | 0.0265 |
| 8,192 | 8,221 | 230.2 ms | 234.6 ms | 0.0280 |
| 16,000 | 16,029 | 477.4 ms | 477.5 ms | 0.0298 |

Source: `summary.csv`, `prefill_sweep_*.json`. 20,000-token point was not captured. With n=3, P99 is an unstable percentile close to the sample maximum and must be treated as indicative only. The 512-token cell shows a cold-first-request pattern: repeat 0 = 34.27 ms vs 21.74 and 20.83 ms for repeats 1–2; no warmup was discarded. Prefill repeats were uniquely seeded, so this is not prefix-cache contamination.

**MFU from existing data (no new GPU run needed):** using `models/qwen2.5-7b.json` (28 layers, hidden 3,584, 7.621B params) and `calc/core.py::prefill_flops`, with the H100-SXM 989 TFLOPS bf16 peak inferred above:

| Server tokens | P50 TTFT | Est. prefill FLOPs | Achieved TFLOPS | MFU |
|---:|---:|---:|---:|---:|
| 541 | 21.7 ms | 8.30e12 | 381.9 | 38.6% |
| 1,053 | 31.9 ms | 1.63e13 | 510.5 | 51.6% |
| 2,077 | 56.3 ms | 3.25e13 | 577.2 | 58.4% |
| 4,125 | 109.5 ms | 6.63e13 | 605.4 | 61.2% |
| 8,221 | 230.2 ms | 1.39e14 | 603.3 | 61.0% |
| 16,029 | 477.4 ms | 2.96e14 | 619.8 | 62.7% |

MFU uses TTFT as the prefill time and the calculator's approximate FLOPs formula (`2*params*n + 2*layers*n^2*d_model`); it includes queueing/network overhead and depends on the assumed SXM peak. The run itself did not compute MFU because `--model-config` and `--peak-tflops` were not passed, so `pred_vs_measured.csv` still has empty prediction columns.

Interpretation: TTFT grows roughly linearly with prompt length (≈30 ms per 1k server tokens above 2k), with a ≈20 ms floor at short prompts inflated by the cold first request. MFU settles around 61–63% for prompts ≥4k.

### 4.2 Concurrent decode (2 repeats per cell, `max_tokens=128`, n=2 — indicative only)

| Server context tokens | Batch | Aggregate tok/s (incl. prefill) | Decode-only tok/s | Approx ITL | 1/ITL (implied) | Requests <128 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1,053 | 1 | 162.9 | 168.7 | 5.93 ms | 168.7 | 0/2 |
| 1,053 | 2 | 324.3 | 168.6 | 5.93 ms | 168.6 | 0/4 |
| 1,053 | 4 | 615.3 | 166.7 | 6.00 ms | 166.7 | 8/8 |
| 1,053 | 8 | 1,135.4 | 164.2 | 6.09 ms | 164.3 | 8/16 |
| 8,221 | 1 | 132.2 | 167.4 | 5.97 ms | 167.4 | 2/2 |
| 8,221 | 2 | 297.7 | 164.3 | 6.09 ms | 164.3 | 0/4 |
| 8,221 | 4 | 558.1 | 161.1 | 6.21 ms | 161.1 | 2/8 |
| 8,221 | 8 | 876.5 | 153.1 | 6.53 ms | 153.1 | 4/16 |

Source: `summary.csv`, `decode_sweep_*.json`. "Aggregate tok/s" is `total completion tokens / total wall time` and therefore **includes prefill**. "Decode-only tok/s" is re-derived from the raw stream as `sum(completion_tokens_server) / sum(total_s - ttft_s)`; "1/ITL" is the implied per-request decode rate from the aggregate estimate. "Approximate ITL" = `(decode wall time)/(completion tokens)`, an aggregate estimate, **not** true per-token ITL/TPOT. The first two columns are different metrics and must not be compared directly.

Interpretation (all percentages indicative at n=2): batch 1→8 scales aggregate throughput **6.97×** at 1k context and **6.63×** at 8k context; decode-only per-request retention at batch 8 is **97.3%** and **91.5%**. The earlier −23% aggregate drop from 1k to 8k at batch 8 is largely a **prefill artifact**: decode-only rate at batch 1 changes only 168.7 → 167.4 tok/s (99.2%) and approximate ITL 5.93 → 5.97 ms. At 8k, batch 1: 128 tokens × 5.97 ms ≈ 764 ms decode + ≈230 ms prefill ≈ 994 ms, matching the reported 132.2 tok/s. **24 of 60** decode requests stopped before 128 tokens, so token-matched throughput needs `ignore_eos`/`min_tokens` in the next run. Prefix caching was enabled and decode repeats shared a prompt, so TTFT values in this table are confounded.

### 4.3 GPU telemetry (`gpu_8b.csv`, 1,102 samples at 1 Hz, 13:55:30–14:13:52 UTC)

The monitor covered setup, the failed startup, idle time, and shutdown, so whole-session averages are not useful: the overall mean power of 96.6 W is mostly idle. Scoped to the benchmark window **14:11:56–14:13:36 UTC** (100 samples), mean power is **177.5 W**, max 621.6 W, max memory 76,933 MiB, max temperature 52 °C. Restricting further to the 17 samples with GPU utilisation >0 gives mean power **439.6 W**, mean utilisation **87.8%**, and mean memory 76,896 MiB.

| Metric | Whole session (context only) | Benchmark window |
|---|---|---|
| Memory used | max 76,933 MiB (75.1 GiB), 90% of 85,521 MiB; idle baseline 503 MiB | max 76,933 MiB; active-sample mean 76,896 MiB |
| Power | mean 96.6 W (misleading), ≈118 W idle plateau with model loaded, peak 621.6 W | mean 177.5 W; active-sample mean 439.6 W; peak 621.6 W |
| GPU / memory utilization | max 100% / 91%; 29 samples >0% | active-sample mean 87.8% |
| Temperature | 30–52 °C | max 52 °C |
| Clocks | SM up to 1,980 MHz, memory 2,619 MHz constant | same |

Derived sanity check (not a direct measurement): the server log reports 14.29 GiB of model weights loaded; dividing by the batch-1 approximate ITL of 5.93 ms gives a lower-bound effective bandwidth of ≈2.6 TB/s, i.e. ≈77% of the 3.35 TB/s H100-SXM reference in `calc/core.py` and **above** the 2.0 TB/s PCIe reference. Together with HBM3 and 621.6 W peak power (above the ~350 W PCIe cap), this points strongly to **SXM**; the "PCIe" string in `COST_LOG.md` belongs to the earlier 0.5B session. Direct `nvidia-smi -q` capture is still a next step.

### 4.4 KV cache: theory vs measured (free validation)

From the pinned Qwen config (`models/qwen2.5-7b.json`): `kv_bytes_per_token = 2 (K and V) × 28 layers × 4 KV heads × 128 dim × 2 bytes = 57,344 B = 56 KiB`. The retry log reports **54.15 GiB** available KV memory and **1,000,448 tokens** capacity (max concurrency 30.53× at 32k tokens/request). Calculator comparison: `54.15 × 1024^3 / 57,344 ≈ 1,013,936` tokens, a **1.35% gap** versus vLLM's reported 1,000,448 — a useful validation that was previously left as an isolated table row. A 20k-token request consumes ≈1.147 GB, so the reported pool fits ≈**50** concurrent 20k requests. No KV-capacity experiment was run (the plan's 1/2/4/8 concurrency would stay far below the boundary); the next run must extend to 16/32/48/64, scrape `/metrics` for KV usage %, waiting requests, and preemptions, and repeat the startup-log comparison for both engines. FP8 KV is an optional extra with a quality caveat.

### 4.5 Reliability and data-quality observations

- First server startup failed in Triton/`gcc` compilation; retry with the same recorded `server_cmd` succeeded. The on-instance fix is **not** in the artifacts, so setup must be scripted before the next paid run.
- Chat-template token overhead was exactly +29 on all prefill and decode prompts — explained and accepted per the go/no-go rule.
- vLLM logged that the model's `generation_config.json` overrode sampling parameters (`temperature=0.7`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`) despite the client sending `temperature=0`; repeatability is reduced.
- Prefix caching was enabled. Prefill repeats were uniquely seeded, so they were not cache-contaminated, but decode repeats shared a prompt and no warmup was discarded. The 512-token cold-first request (34.27 ms then 21.74/20.83 ms) is consistent with missing warmup.
- With n=3 prefill and n=2 decode, P50/P99 and derived percentages are indicative only; no variance estimate was collected.
- The session directory name `142000Z` does not match the actual event window (13:55–14:13 UTC); use the recorded timestamps, not the folder name, for cost accounting.
- `summary.csv` and `pred_vs_measured.csv` contain 14 rows (6 prefill, 8 decode). All prediction columns in `pred_vs_measured.csv` are empty because the run did not pass `--model-config` or `--peak-tflops` and `results/predictions.csv` had no Qwen 7B row at run time; a Qwen row was added offline and MFU was re-derived in §4.1, but the join has not been regenerated.
- `SESSION_STATE.md` still claims no GPU run exists, and `COST_LOG.md` has no row for this 8B session; both are stale.
- `results/raw/` remains append-only; no raw file was edited.

## 5. What is done vs. still missing

**Done:** calculator + 7 tests; all benchmark clients and orchestration scripts written; dry-run/smoke path; env/engine/server metadata capture; first real GPU measurements for one model/engine (2 of 7 benchmark clients actually exercised); GPU telemetry; CSV/plot/join exports; MFU and KV theory validation re-derived offline from existing artifacts; verified Qwen config snapshot at `models/qwen2.5-7b.json`; tarball transferred and organized into `results/raw/`.

**Missing / incomplete:**
- Measurement controls: warmup discards, unique decode prompts or caching off, `ignore_eos`/`min_tokens` to stop early finishes, ≥5 repeats with variance, scripted setup for the Triton/`Python.h` failure.
- Decode analysis: decode-only throughput and true per-token ITL/TPOT are derived/estimated offline, not instrumented in the run; `decode_itl_s_approx` is still an aggregate estimate.
- Prefill 20k, decode 20k context, batch 16/32, long-context server variant, MFU computed inside the benchmark client (currently offline only).
- Full KV experiment (16/32/48/64 concurrency, `/metrics` scraping, preemptions, FP8 KV), SGLang comparison, prefix-cache/load/chunked-prefill/quant experiments, quality checks.
- Prediction-vs-measured join populated from `results/predictions.csv`; `SESSION_STATE.md` still says no GPU run exists; `COST_LOG.md` has no row for the 8B session.
- Hardening: missing-`usage` guard, prompt-mismatch pass/fail automation, append-mode GPU monitor, `chunked_prefill.py` injection timing bug, deterministic sampling (`--generation-config vllm`).
- Multi-GPU/1T figures remain **projections** with no calibrated communication overhead.

## 6. Recommended next steps (priority order)

1. **No GPU spend needed now:** re-derive decode-only throughput from stream timestamps (done in §4.2), finish MFU (§4.1) and KV theory-vs-measured (§4.4), and record the SXM evidence (§4.3). A Qwen row is now in `results/predictions.csv`; upgrade `analysis/pred_vs_measured.py` to join on model + metric with error % and regenerate the session join.
2. **Fix measurement controls in code before the next run:** write `scripts/setup_gpu_env.sh` (Python headers, pinned deps, `vllm download-kernels`, compile check); add warmup (2 discarded requests/cell), unique decode seeds or caching off, `ignore_eos` + `min_tokens=128`, `--generation-config vllm`, a measured chunk-ITL summary, `/metrics` scraping, and windowed GPU stats. Fix `chunked_prefill.py` injection and `gpu_monitor.py` overwrite.
3. **Bookkeeping:** update `COST_LOG.md` with this session's actual start/stop, `$/hr`, spend, and startup-failure note; update `SESSION_STATE.md`; note the folder-name/time mismatch; decide whether to version raw data (`.gitignore` excludes `results/raw/*` except `.gitkeep`).
4. **New append-only GPU session:** pass `--model-config models/qwen2.5-7b.json --peak-tflops 989` to `bench/prefill_sweep.py`; use ≥5 repeats with variance; run prefill 20k and decode 16,384/32,768 as a separately recorded server variant; extend KV to 16/32/48/64 with metrics and optional FP8 KV; copy tarball off-instance before shutdown.
5. **Engine/extra experiments (budget permitting):** separate SGLang venv with matched effective KV capacity, prefix cache on/off with hit rates, chunked-prefill on/off with verified flags and `max_num_batched_tokens`, load saturation, FP8/AWQ comparison with manual quality checks.

## 7. Artifact index

```
results/raw/session_20261125T142000Z/
  gpu_8b.csv
  summary.csv
  pred_vs_measured.csv
  prefill_sweep_vllm_Qwen_Qwen2.5-7B-Instruct_2026-11-25T14-11-59.237063+00-00.json
  decode_sweep_vllm_Qwen_Qwen2.5-7B-Instruct_2026-11-25T14-12-38.162411+00-00.json
  server_info_vllm_Qwen_Qwen2.5-7B-Instruct_2026-11-25T14-10-36.445801+00-00.json
  server_8b.log, server_8b_retry.log
  git_commit.txt
  plots/decode_tps.png, prefill_ttft.png, decode_itl_approx.png
```

Added config snapshot for the offline MFU/KV analysis: `models/qwen2.5-7b.json`.

Original tarball: `/home/vansh/llm_results/session_20261125T142000Z_8b.tar.gz`; extracted copy: `/home/vansh/llm_results/llm_inference_run/results/raw/session_20261125T142000Z