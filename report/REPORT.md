# H100 LLM Inference Benchmark Lab - Report (Draft)

## Status
Draft scaffold. Fill with measured numbers from `results/raw/` and predictions from `results/predictions.csv` / `calc/`.

## Environment
- GPU SKU:
- Driver/CUDA:
- vLLM version/flags:
- SGLang version/flags:
- Date:

## Predicted vs Measured
| Model | Metric | Predicted | Measured | Error | Source |
|---|---|---:|---:|---:|---|

## 20k Prefill (TTFT/MFU)
| Model | Engine | P50 TTFT (s) | P99 TTFT (s) | MFU | Source |

## Decode / ITL
| Model | Engine | Context | Batch | P50 ITL (ms) | Tok/s | Source |

## 1T Projection (Projection, Not Measurement)
State assumptions: MFU, bandwidth utilization, interconnect, KV dtype, parallelism.
