# Next H100 Run Plan

This plan closes the gaps from [`H100_SESSION_20261125_ANALYSIS.md`](report/H100_SESSION_20261125_ANALYSIS.md) and incorporates the 2026-11-25 review of this plan. The next GPU run is for controlled measurement and validation, not production deployment. Keep all artifacts in a new `results/raw/session_<UTC timestamp>/` directory; do not alter existing raw sessions.

## Goals and completion criteria

By the end of the next run, aim to have:

1. A clean, repeatable GPU environment with Python headers and compatible FlashInfer kernels available before starting the model server, and the GPU variant (SXM vs PCIe) confirmed from `nvidia-smi -q` rather than inferred.
2. A Qwen2.5 7B prediction row based on the exact model config, runtime dtype, and actual GPU variant, including KV bytes/token, expected KV token capacity, and expected concurrency at 20k context, with a populated prediction-to-measurement comparison.
3. Repeated baseline prefill and decode measurements on vLLM and SGLang using matching model revision, tokenizer, input cases, generation settings (including fixed output length and temperature 0), and effective memory/KV limits.
4. Bounded GPU measurements for KV concurrency/capacity (up to the queueing/preemption boundary), load, prefix cache (with hit-rate metrics), and chunked-prefill interference.
5. Real per-chunk/per-token ITL timestamps reported separately from `decode_itl_s_approx`, and GPU utilization/power statistics reported only inside benchmark windows.
6. Complete artifacts, final cost entry, and a tarball copied off the GPU before stopping the instance.

Do not claim completion of goals whose comparison or correctness gate failed. Quantization and model quality evaluation are out of scope for this run unless time and budget remain after the goals above.

## Before renting or starting an instance

Complete these on the local checkout first:

- [ ] Review the prior session artifacts and this plan. Choose an ungated model ID and pin the exact model and tokenizer revisions. Recommended baseline: `Qwen/Qwen2.5-7B-Instruct` to match the prior run.
- [ ] Decide the allowed spend and time cap before launch. Record provider, hourly price, GPU SKU (PCIe or SXM), storage price if applicable, and who will stop the instance. Do not start if the spend cap or stop procedure is unknown.
- [ ] Recover the prior session's actual billable duration and spend from provider billing/instance records; fill the prior H100 cost row in `COST_LOG.md`. The checked-in earlier row refers to a different 0.5B smoke session and is not the 14:00 UTC Qwen session.
- [ ] Verify `requirements-gpu.txt` and setup instructions install Python development headers (the prior first startup failed compiling Triton because `Python.h` was absent). Make the install step explicit for the chosen OS image.
- [ ] Add a setup step to install/cache FlashInfer kernels compatible with the pinned vLLM build, then document the successful kernel version. Avoid discovering kernel downloads/compiles after the paid instance is running the benchmark.
- [ ] Prepare an isolated vLLM environment and an isolated SGLang environment. Pin and record versions; do not install both engines into one environment.
- [ ] Qwen2.5 7B config is now snapshotted at `models/qwen2.5-7b.json` from the pinned HF config (28 layers, hidden 3,584, **28** attention heads, 4 KV heads, head_dim 128, 7.621B params). Verify the model revision still matches before the next run; the earlier draft's "32 attention heads" was wrong.
- [ ] Compute the MFU row from **existing** data now, before spending on another GPU session: with `models/qwen2.5-7b.json` and the SXM 989 TFLOPS bf16 reference, 16,029 server tokens in 0.477 s gives ≈620 TFLOPS / ≈63% MFU (see `report/REPORT.md`). A Qwen row with KV fields is now in `results/predictions.csv`; add MFU to the table/prediction join on the next analysis pass. Keep projection assumptions labeled; do not substitute Llama 8B values.
- [ ] Extend the prediction row with KV fields: `kv_bytes_per_token`, expected max KV tokens, and expected max concurrency at 20k context. Use `calc/core.py::kv_bytes_per_token` and `kv_capacity_tokens`; Qwen2.5 7B GQA gives `2*28*4*128*2 = 57,344 B = 56 KiB` per token in bf16.
- [ ] Prepare a small fixed prompt corpus and fixed generation settings. Include short and long inputs, and record locally intended token counts plus server-reported counts so the +29 chat-template tokens seen previously are explicit.
- [ ] Make the following code changes locally before the paid run (all are cheap and prevent invalid measurements):
  - Expose `ignore_eos=true` and `min_tokens=128` (or an equivalent `--extra-sampling-json`) in `bench/prefill_sweep.py` / `bench/decode_sweep.py`; `bench/common.py::post_chat` already accepts an `extra` payload but no CLI currently forwards it.
  - Add a measured inter-token latency summary from `chunk_itls_s` in `analysis/` and keep it in a separate column from `decode_itl_s_approx`.
  - Add 1 Hz `/metrics` scraping alongside `bench/kv_capacity.py` and `bench/prefix_cache.py`, saving raw text plus a parsed subset.
  - Make GPU telemetry analysis filter samples to recorded benchmark windows instead of averaging the whole session.
  - Give decode repeats unique prompt seeds (prefill already uses `seed=length*1000+repeat`; decode currently uses `seed=context`), or disable prefix caching for the baseline as specified below.
- [ ] Script the setup instead of relying on notes: add `scripts/setup_gpu_env.sh` that installs Python headers/`python3-dev`, pinned `requirements-gpu.txt`, runs `vllm download-kernels` for the pinned vLLM build, performs a small Triton/FlashInfer compile+import check, and writes versions to the session folder. The prior startup failure was a missing `Python.h` during Triton compilation; an undocumented manual fix is not reproducible.
- [ ] Fix bookkeeping before launching: `SESSION_STATE.md` still says no GPU run exists, the 8B session has no `COST_LOG.md` row, and the folder `session_20261125T142000Z` spans events from 13:55–14:13 UTC (the name is not the real start time). Record the actual start/stop in the cost log and note the naming discrepancy.
- [ ] Be explicit about test coverage in the next report: only `calc/` has automated tests (7 passing); of seven benchmark clients, only `prefill_sweep.py` and `decode_sweep.py` have touched a real server. Results from `bench/chunked_prefill.py` are untrusted until its long-request injection bug is fixed and tested.
- [ ] Make sure the repository revision to run includes the fixes and plan, and note its commit. Keep the session folder append-only.

## Instance timebox and stop gates

Set the actual clock and spend caps from provider pricing before launch. Suggested sequence:

| Phase | Suggested cap | Gate to continue |
|---|---:|---|
| Environment capture and setup checks | 10 min | GPU variant/memory type, driver, CUDA, Python headers, engine versions, and cached kernels recorded |
| vLLM tiny smoke | 10 min | dry-run succeeds, then real smoke has usage counts, no errors/OOM, metadata recorded |
| vLLM baseline (prefill + decode) | 30 min | prefill lengths and decode matrix complete with expected request counts and fixed output lengths |
| vLLM feature experiments (KV, prefix, chunked, load) | 35 min | each feature has a controlled baseline/variant pair, metrics capture, and output JSON |
| Long-context decode variant | 15 min | separate server config recorded with its own KV capacity and flags |
| SGLang baseline | 25 min | same parity gates and case matrix as vLLM |
| Analysis, export, shutdown | 10 min | cost, summary, plots, comparison, and off-instance archive complete |

These are planning caps, not provider estimates. If the total exceeds the approved budget, skip experiments in reverse priority order: SGLang extras, load duration/rates, feature experiments, long-context variant, then reduce baseline cases. Preserve smoke, environment capture, one repeated baseline per engine, analysis, export, and shutdown.

**Stop immediately** on missing server usage, wrong model/revision, unexplained prompt mismatch, repeated server crash/OOM, incompatible engine setup, or spend/time cap. Save logs and partial outputs, write the failure reason, export artifacts, and stop the instance. Do not retry expensive setup indefinitely.

## Run procedure

### 1. Capture environment and start cost tracking

Create a new UTC session directory and record:

- Provider/instance identifier, price, start time, exact GPU name, memory type and power limit from `nvidia-smi -q -d MEMORY,POWER`, PCIe/SXM variant, driver, CUDA, OS, Python, disk space. Existing data already points strongly to **SXM**: HBM3 in `gpu_8b.csv`, peak power 621.6 W (above the ~350 W PCIe cap), and ≈2.6 TB/s implied bandwidth (above the 2.0 TB/s PCIe reference). The "PCIe" string in `COST_LOG.md` belongs to the earlier 0.5B session, not this one. Still capture `nvidia-smi -q` to confirm directly rather than rely on inference.
- Repository commit, model/tokenizer revision, vLLM/SGLang versions, PyTorch version, package freeze, and exact server commands.
- Kernel package/version and whether precompiled kernels are present.
- Start the matching row in `COST_LOG.md` immediately. Update stop time and actual spend as soon as the instance stops.

Run `nvidia-smi`, `nvidia-smi -q -d MEMORY,POWER`, and Python/Triton/FlashInfer import or kernel checks before loading model weights. Confirm Python headers are installed and a small compile check passes. If any setup check fails, repair once within the setup cap; otherwise stop and export the logs.

### 2. Tiny smoke gate on vLLM

Use the existing `Qwen/Qwen2.5-0.5B-Instruct` smoke first, with `--smoke --dry-run`, followed by real smoke. Keep its session artifacts separate from the 7B baseline if convenient, but within the same session directory.

Proceed only if:

- Dry-run creates JSON and makes no server calls.
- `/health`, `/version`, model identity, server command, git commit, and environment metadata are captured.
- Every real request has `prompt_tokens_server` and `completion_tokens_server`.
- Prompt mismatch is at most 64 tokens or 5%, and any chat-template difference is explained. A mismatch within 64 but above 5% must be called out, as with the prior +29-token result.
- No server error, crash, or OOM appears in the log.

If the tiny smoke fails, do not start the 7B tests.

### 3. Matched Qwen prediction and vLLM baseline

Before measurements, confirm the Qwen model config snapshot and prediction row match the model revision and actual hardware. Use these 7B settings for comparison with the earlier run unless a deliberate deviation is recorded:

- vLLM server flags: `--max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto --kv-cache-dtype auto --enable-chunked-prefill`, with **`--enable-prefix-caching` omitted for the baseline**. Prefill repeats are already uniquely seeded (`seed=length*1000+repeat` in `bench/prefill_sweep.py`), but decode repeats currently use `seed=context` and share a prompt, so the prior run's cached decode numbers are ambiguous. Record this deviation; cached behavior is measured separately in section 4.
- Generation settings: `temperature=0`, `--generation-config vllm` to prevent the model's `generation_config.json` from overriding sampling values, and `ignore_eos=true` with `min_tokens=128` for decode cells. Verify `completion_tokens_server == 128` for every decode request; mark a cell invalid if requests stop early.
- Warmup policy: **2 discarded requests per cell** (same prompt family, same generation settings) before recording any timed samples. Log the warmup count and confirm the first measured request is not included in summaries.
- Prefill: `512,1024,2048,4096,8192,16000,20000`, at least 5 repeats; add 20,000 only after confirming context and memory headroom.
- Decode: contexts `1024,8192,16384`, batches `1,2,4,8`, at least 3 repeats, 128 output tokens. Add context `32768` as a **separate server variant** with `--max-model-len 33792` (prompt+29 chat-template tokens+128 output tokens exceed 32768); record that server command and its own startup KV capacity, and do not mix its throughput cells into the main matrix.
- Use the same prompt text/revision, tokenizer, sampling parameters, warmup policy, and output limits across both engines. Record the effective generation config.

The repository `scripts/run_sweep.py` defaults to five prefill repeats and three decode repeats. Pass explicit lengths, contexts, and batches so both engines use the exact same matrix. Store outputs directly in the new raw session directory.

After each matrix, verify observed request counts, server usage, output lengths, metadata, and errors before starting more work. Report `aggregate_tokens_per_s` (which includes prefill wall time) separately from **decode-only throughput** computed as `sum(completion_tokens_server) / sum(total_s - ttft_s)` from stream timestamps; the prior 132.2 vs 167.4 tok/s discrepancy at 8k/batch 1 is this prefill inclusion, not a KV-induced decode slowdown (approximate ITL barely moves, 5.93 → 5.97 ms from 1k to 8k at batch 1). Report both `chunk_itls_s` percentiles (measured timestamp gaps between stream deltas) and `decode_itl_s_approx` (aggregate estimate); do not label the latter true ITL/TPOT. Note that one delta can contain multiple tokens, so `chunk_itls_s` is a per-chunk proxy unless the engine streams one token per delta — verify `output_chunks` vs `completion_tokens_server`. In the prior run 24/60 decode requests stopped before 128 tokens; the new `ignore_eos`/`min_tokens` gate must bring that to zero.

### 4. Feature measurements on vLLM

For any feature comparison, use separate runs/server commands with one variable changed. Use the baseline server configuration as control and explicitly record flags and effective settings in each JSON/log. Keep the same model revision and prompt inputs.

1. **KV capacity/concurrency:** run `bench/kv_capacity.py` with a 20,000-token target, `max_tokens=16`, and concurrency `1,2,4,8,16,32,48,64` (at least 5 repeats if budget permits; shorten duration if needed). Qwen2.5 7B uses 56 KiB/token, so a 20k request is ≈1.147 GB; the prior vLLM startup reported 1,000,448 KV tokens available (54.15 GiB), i.e. room for ≈50 concurrent 20k requests. Stopping at 8 can never reach the boundary. Do **not** look for an OOM boundary: vLLM queues or preempts when KV is full. Scrape `/metrics` at 1 Hz during every cell and record KV cache usage %, waiting requests, and preemption count (e.g. `vllm:gpu_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total`; record SGLang's equivalent names if they differ). Capture the startup line `GPU KV cache size: X tokens` and maximum concurrency for both engines, then compare with `kv_bytes_per_token * available_kv_bytes` from the calculator and with the prediction row. The prior data already gives a free validation: `54.15 GiB / 57,344 B ≈ 1,013,936` tokens vs `1,000,448` reported, a **1.35% gap**; reproduce this for both engines rather than treating the startup numbers as an isolated table row.
2. **Prefix cache:** compare cache enabled vs disabled with repeated prefixes. Test several prefix lengths (e.g. 2,048 / 8,192 / 16,384) and, if the script is extended, several shared-prefix fractions rather than one identical prefix. Record the cache hit rate from `/metrics` for each run; without a hit-rate curve, a TTFT difference is not evidence of cache behavior.
3. **Chunked prefill interference:** compare chunked prefill enabled vs disabled using `bench/chunked_prefill.py`, background concurrency 4 or 8, long prompt 16,000 tokens, and short foreground requests. Verify in the startup log that the flag actually took effect on the pinned vLLM version (newer versions can change or ignore defaults) and record `max_num_batched_tokens`, which controls chunk size behavior. Save both server commands and report short-request TTFT under long-prompt interference.
4. **Load:** run `bench/load_test.py` with rates `0.5,1,2,4`, duration 30 seconds initially, 512 input tokens and 128 output tokens. Extend duration only if capacity and budget allow. Report errors and latency percentiles with throughput.
5. **Optional FP8 KV:** if budget remains, run one extra decode/KV cell with `--kv-cache-dtype fp8` (or SGLang equivalent) using the same model and prompts. Expect roughly doubled KV capacity; state that output quality may change and no quality gate is being applied.
6. **Engine memory parity:** vLLM uses `--gpu-memory-utilization` while SGLang uses `--mem-fraction-static`. Do not compare KV capacity unless both engines end up with comparable KV bytes/tokens; choose settings that match effective KV capacity, record both values and the resulting startup token capacities, and exclude cells where parity was not achieved.

Avoid running these variants concurrently. Stop the server cleanly between configuration changes and verify the next server's command/flags before sending requests.

### 5. SGLang baseline and fair comparison

Switch to the isolated SGLang environment only after vLLM artifacts are safely written. Use the same pinned Qwen/tokenizer revision, dtype, context lengths, prefill lengths, batch levels, repeats, prompt corpus, output limits, generation parameters, and effective KV/memory capacity. Translate engine flags as needed and record the actual command; do not assume similarly named flags have identical behavior.

Repeat the tiny smoke gate for SGLang before running its 7B baseline. Capture SGLang's startup token capacity and `/metrics` equivalents of KV usage, waiting requests, and preemption count. For an apples-to-apples comparison, compare only matched successful cells. List any unsupported feature or unavoidable setting mismatch separately and exclude that cell from direct performance claims.

## Prediction and analysis requirements

- Join measured data with the Qwen prediction row using exact model identity and compatible prompt/context/metric definitions. Current `analysis/pred_vs_measured.py` only joins on model name; verify the output has non-empty prediction columns and no accidental duplicates before interpreting it.
- Report measured values beside theoretical values, percent error, exact assumptions, source model config, actual GPU variant, dtype, and whether the result is a measured metric or projection. Include the KV comparison: calculated bytes/token and capacity vs both engines' startup-reported token capacity and observed queueing/preemption boundary.
- Calculate/report MFU only if the model FLOPs and hardware peak used by the calculation are defined and recorded. Otherwise leave it unavailable and state why; do not backfill with an unverified config.
- Regenerate `summary.csv`, plots, and prediction join inside the session folder. Never place generated session outputs over existing raw runs.
- Report prefill, decode, ITL, and KV summaries with repeat count and distribution. Use at least 5 repeats per cell, and publish mean, P50, min, max, and either standard deviation or the full sample list; with the prior n=2 decode / n=3 prefill, percentages such as "87% retention" or "−23%" are **indicative only** and must not be presented as stable results. Five repeats are a minimum for baseline comparison, not enough to claim production tail latency; use more repeats/load duration for SLO work.
- Separate throughput definitions in every summary: `aggregate_tokens_per_s` includes prefill, decode-only throughput uses streaming timestamps, and `1/decode_itl_s_approx` is an implied per-request decode rate. Never compare the first two as if they were the same metric.
- For GPU monitor CSVs, compute power/utilization/memory statistics only from samples whose timestamp falls inside a recorded benchmark window; explicitly exclude setup, idle, and shutdown periods.

## Required final archive before stopping

In the session directory, ensure these exist where applicable:

- Environment capture including `nvidia-smi -q -d MEMORY,POWER`, package versions, GPU monitor CSV, exact server commands, and server logs for both engines.
- Model/tokenizer revision and config snapshot; prediction assumptions/input row including KV fields.
- Raw prefill/decode and feature experiment JSON for each engine/configuration, plus `/metrics` captures for KV and prefix-cache runs.
- `summary.csv`, `pred_vs_measured.csv`, and plots, with measured chunk-ITL and approximate ITL in separate columns.
- A short `session_notes.md` with skipped tests, failures, deviations (including prefix caching off in baseline, long-context config, FP8 KV), and status for each goal.
- `git_commit.txt` matching the code used.

Then update `COST_LOG.md` with stop UTC, actual duration, rate, total spend, provider/instance reference, and session folder. Create a compressed archive of only the new session directory and copy it to durable local storage. Verify the copied archive can be listed and contains the summary and raw JSON. Stop/pause the instance and confirm its state in the provider console.

## Priority order if time is cut

1. **No GPU needed:** re-derive decode-only throughput from the existing stream timestamps, compute MFU with `models/qwen2.5-7b.json`, finish the KV theory-vs-startup comparison, and infer/confirm SXM from power + bandwidth + HBM3. Update `REPORT.md`, `SESSION_STATE.md`, and `COST_LOG.md` accordingly.
2. Fix measurement controls in code: warmup (2 discarded requests/cell), unique decode prompts or caching off in baseline, `ignore_eos` + `min_tokens=128`, temperature 0 via `--generation-config vllm`, and real per-chunk ITL summary.
3. Script the environment setup so the Triton/`Python.h` failure cannot recur.
4. On the next GPU run, use at least 5 repeats with variance reported, then expand KV to 16/32/48/64 with `/metrics` scraping, startup-log capture, and optional FP8 KV.
5. Add 16,384/32,768 decode contexts as a separately recorded server variant, then SGLang parity, load/chunked-prefill extras, and further prefix-cache variants.
6. Only then consider quantization/quality work.

## Definition of done

The run is complete when the tiny smoke and both engine baselines pass their gates, vLLM feature experiments have controlled variants or are explicitly recorded as skipped, matched predictions (including KV) and analysis are generated, actual spend is logged, and the archive is verified off-instance. Anything not meeting those checks remains open for a later run.
