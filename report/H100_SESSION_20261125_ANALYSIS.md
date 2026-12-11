# H100 Run Analysis — 25 November 2026

## Executive summary

The project scaffold was successfully exercised on one NVIDIA H100 80 GB using vLLM and `Qwen/Qwen2.5-7B-Instruct`. The run completed a six point prefill sweep and a decode sweep over two context lengths and four concurrency levels. The server returned usage counts, the analysis pipeline produced CSV summaries and plots, and all artifacts are now preserved under [`results/raw/session_20261125T142000Z/`](../results/raw/session_20261125T142000Z/).

This is a useful first end-to-end GPU benchmark, not a complete deployment or a full validation of the original project. There was no SGLang run, no second model/quantization comparison, no KV capacity or load/interference experiments, and no prediction-vs-measurement comparison on a matched model/hardware pair. The prefill run did not calculate MFU.

## What was run on the GPU

- **Hardware:** NVIDIA H100 80 GB HBM3 (the logs identify an H100 PCIe 80 GB in the cost log); driver `580.196.07`; CUDA build `13.0`; Python `3.12.3`.
- **Serving engine:** vLLM `0.34.0`.
- **Model:** `Qwen/Qwen2.5-7B-Instruct`, served with `--max-model-len 32768`, `--gpu-memory-utilization 0.90`, `--dtype auto`, `--kv-cache-dtype auto`, `--enable-prefix-caching`, and `--enable-chunked-prefill`.
- **Prefill:** target prompt lengths 512, 1,024, 2,048, 4,096, 8,192, and 16,000 tokens; three requests per length; one generated token per request.
- **Decode:** context lengths 1,024 and 8,192; concurrency 1, 2, 4, and 8; two repeats per combination; up to 128 generated tokens per request.
- **Telemetry:** 1,102 GPU monitor samples over approximately 18 minutes. Maximum recorded memory use was 76.9 GB; the monitor saw GPU utilization up to 100%. Most monitor samples were idle, so its overall average should not be treated as benchmark utilization.
- **Source revision:** run metadata records commit `dd74ed245007cec3d97097a3cfc0bc062156e775`, which matches the checked out project revision.

The server command and environment are recorded in the raw JSON and server info file. vLLM's launch log notes that `gpu_memory_utilization=0.90` capped its allocation at 71.26 GiB. The server's model generation defaults overrode sampling defaults (`temperature=0.7`, `top_p=0.8`, etc.). These settings matter for repeatability.

## Measured prefill latency

Each row has three requests. Latencies are from the recorded `summary.csv`; no MFU was computed because the benchmark JSON had no model FLOP configuration or peak TFLOPS value.

| Target input tokens | Server prompt tokens | P50 TTFT (ms) | P99 TTFT (ms) |
|---:|---:|---:|---:|
| 512 | 541 | 21.7 | 34.0 |
| 1,024 | 1,053 | 31.9 | 36.1 |
| 2,048 | 2,077 | 56.3 | 58.4 |
| 4,096 | 4,125 | 109.5 | 111.2 |
| 8,192 | 8,221 | 230.2 | 234.6 |
| 16,000 | 16,029 | 477.4 | 477.5 |

The server consistently counted 29 more prompt tokens than the locally targeted input, consistent with an added chat template. The discrepancy is within the project's absolute 64-token acceptance rule and is documented in every request. For short prompts it exceeds 5% of the target, so subsequent reports should keep the explicit template explanation rather than claiming a universal 5% match.

## Measured decode throughput

Throughput is aggregate output tokens per second across concurrent requests. The ITL value is an **approximation** (`decode_time / completion_tokens`), not true per-token latency. Each table cell summarizes two repeats.

| Context tokens | Concurrent requests | Aggregate output tok/s | Approx. decode ITL (ms) |
|---:|---:|---:|---:|
| 1,024 | 1 | 162.9 | 5.93 |
| 1,024 | 2 | 324.3 | 5.93 |
| 1,024 | 4 | 615.3 | 6.00 |
| 1,024 | 8 | 1,135.4 | 6.09 |
| 8,192 | 1 | 132.2 | 5.97 |
| 8,192 | 2 | 297.7 | 6.09 |
| 8,192 | 4 | 558.1 | 6.21 |
| 8,192 | 8 | 876.5 | 6.53 |

At concurrency 8, aggregate throughput was about 6.97x the single-request rate at 1,024 context and 6.63x at 8,192 context. Per-request latency rises slightly with concurrency and longer context. These are short bounded runs with two repeats, so treat them as baseline measurements rather than stable service capacity or an SLA.

## Comparison with predictions

The generated [`pred_vs_measured.csv`](../results/raw/session_20261125T142000Z/pred_vs_measured.csv) contains the benchmark rows, but its theoretical prediction columns are blank for this run. The checked-in [`predictions.csv`](../results/predictions.csv) contains predictions for Llama 3.1 8B on an H100 SXM, while this measurement is Qwen2.5 7B on the H100 PCIe described by the run logs. Therefore, a numeric prediction error would be misleading. The prediction join pipeline ran, but a valid matched theory-versus-measurement result remains outstanding.

## Startup and operational notes

The first server attempt failed at Triton compilation because the environment lacked `Python.h`; the first startup log records the failure. The retry log records a successful server startup and the completed measurements. It also warns that matching precompiled FlashInfer kernels were missing, which can trigger compile/download startup work. This environment issue should be fixed or documented in the GPU setup instructions before the next paid run.

The prefill outputs generated one token; they validate request/token accounting and TTFT collection, not model quality. Decode prompts are generated benchmark text, not a representative production workload. The server log includes a forced process cleanup during shutdown, though the raw benchmark artifacts are present.

## Project implementation status

### Completed and demonstrated

- Theory calculator and model configuration scaffolding exist in `calc/` and `models/`.
- Benchmark clients exist for prefill, decode, KV capacity, load, prefix cache, chunked-prefill interference, and quantization comparison.
- The vLLM serving and environment capture path worked on the H100 after retrying startup.
- Prefill and concurrent decode benchmark flows executed on real hardware and recorded JSON with server version, command, environment, git revision, request usage, and timing data.
- GPU telemetry, CSV aggregation, prediction-join output, and the three requested plot artifacts were generated and archived.
- The run used the exact source commit currently checked out, making this data traceable to the repository revision.

### Still incomplete or not demonstrated by this run

- **SGLang:** no SGLang startup or measurements.
- **Broader experiments:** no real GPU run for KV capacity, load test, prefix cache, chunked-prefill interference, or quantization comparison. Although prefix caching and chunked prefill were enabled on the server, this sweep did not isolate or compare those features.
- **Prediction validation:** theoretical values are not populated for this Qwen/H100 PCIe run; the existing prediction row targets a different model and H100 variant.
- **Prefill efficiency:** MFU/achieved TFLOPS are null because model FLOP metadata and peak TFLOPS were unavailable in the run configuration.
- **Decode latency quality:** true token-by-token ITL is not measured; the reported ITL remains an estimate.
- **Model quality:** there is no correctness or quality evaluation, especially for quantized models.
- **Statistical confidence:** prefill has three repeats and decode has two, too few for strong tail-latency or capacity claims.
- **Cost accounting:** `COST_LOG.md` has the earlier 0.5B session but does not yet record this H100 session's provider price, start/stop time, duration, or spend.
- **Environment setup:** the first startup attempt failed for missing Python headers, and FlashInfer kernels were not preinstalled.

## Recommended next steps

1. Add a matched Qwen2.5 7B/H100 PCIe prediction input and rerun the join so theory error is meaningful; record the precise dtype/model configuration used by vLLM.
2. Fix the missing Python development headers and install/cache compatible FlashInfer kernels in the GPU environment setup.
3. Repeat the baseline with more samples and a representative prompt set; retain the chat-template token accounting.
4. Run the planned KV-capacity and sustained-load experiments, then isolate prefix-cache and chunked-prefill effects with controlled on/off comparisons.
5. Run the same documented matrix on SGLang and ensure identical model revision, dtype, context, and generation settings before comparing engines.
6. Add engine-provided token timestamps if true ITL is required, and add a separate quality check before drawing conclusions from quantization runs.
7. Complete the missing cost entry in `COST_LOG.md` from the provider billing/session record.

## Artifact index

- [Run summary](../results/raw/session_20261125T142000Z/summary.csv)
- [Prefill JSON](../results/raw/session_20261125T142000Z/prefill_sweep_vllm_Qwen_Qwen2.5-7B-Instruct_2026-11-25T14-11-59.237063+00-00.json)
- [Decode JSON](../results/raw/session_20261125T142000Z/decode_sweep_vllm_Qwen_Qwen2.5-7B-Instruct_2026-11-25T14-12-38.162411+00-00.json)
- [Prediction join](../results/raw/session_20261125T142000Z/pred_vs_measured.csv)
- [GPU telemetry](../results/raw/session_20261125T142000Z/gpu_8b.csv)
- [Server metadata](../results/raw/session_20261125T142000Z/server_info_vllm_Qwen_Qwen2.5-7B-Instruct_2026-11-25T14-10-36.445801+00-00.json)
- [Prefill plot](../results/raw/session_20261125T142000Z/plots/prefill_ttft.png), [decode throughput plot](../results/raw/session_20261125T142000Z/plots/decode_tps.png), [approximate ITL plot](../results/raw/session_20261125T142000Z/plots/decode_itl_approx.png)
- [Initial server log](../results/raw/session_20261125T142000Z/server_8b.log) and [retry log](../results/raw/session_20261125T142000Z/server_8b_retry.log)
