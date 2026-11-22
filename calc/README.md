# Calculator assumptions

- `weights_memory = total_params * bytes_per_param`. Decimal param counts; bytes reported as raw bytes and human GiB (`1024**3`) in CLI.
- `prefill_flops = 2*active_params*n + 2*layers*n^2*d_model` (forward). Attention term is causal-dominant approximation.
- `prefill_time = prefill_flops / (peak_tflops*1e12*MFU)`. MFU is empirical calibration input.
- `decode_time_per_token_s` is **per generated token per request** for batch `B`: `(active_weight_bytes + kv_bytes_per_token*context*B)/num_gpus / (HBM_BW*bw_util) / B`.  
  - `num_gpus=1`: single-GPU memory-bound read.  
  - `num_gpus>1`: idealized TP sharding, **no communication overhead**; label as projection.
- 1T workshop example: 2TB BF16 weights, 25 H100s => ~24ms/token idealized (projection). Single H100 idealized read is ~0.597s/token.
- Ridge point `peak_FLOPs/HBM_BW` in FLOPs/byte. H100 SXM ref: 989 TFLOPS BF16, 3.35 TB/s.
- All projections must be labeled projections; validate against measured MFU/bw_util before using.
