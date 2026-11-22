from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import (
    GPU_SPECS,
    ModelConfig,
    decode_time_per_token_s,
    kv_bytes_per_token,
    kv_capacity_tokens,
    min_gpus_for_weights,
    prefill_flops,
    prefill_time_s,
    ridge_point_flops_per_byte,
    weights_memory_bytes,
)


def load_model_config(path: str | Path) -> ModelConfig:
    data = json.loads(Path(path).read_text())
    return ModelConfig(
        name=data.get("name", Path(path).stem),
        total_params=float(data["total_params"]),
        active_params=float(data.get("active_params", data["total_params"])),
        layers=int(data["layers"]),
        hidden_size=int(data["hidden_size"]),
        kv_heads=data.get("kv_heads"),
        head_dim=data.get("head_dim"),
        num_attention_heads=data.get("num_attention_heads"),
        attention_type=data.get("attention_type", "gqa"),
        kv_lora_rank=data.get("kv_lora_rank"),
        qk_rope_head_dim=data.get("qk_rope_head_dim"),
    )


def human_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"


def _dtype_peak_tflops(gpu: dict, dtype: str) -> float:
    if dtype in ("fp8", "int8"):
        return float(gpu.get("fp8_tflops", gpu["bf16_tflops"]))
    return float(gpu["bf16_tflops"])


def main() -> None:
    p = argparse.ArgumentParser(description="LLM inference theory calculator")
    p.add_argument("--model-config", required=True)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--kv-dtype", default="bf16")
    p.add_argument("--gpu", default="h100-sxm", choices=sorted(GPU_SPECS))
    p.add_argument("--prompt-tokens", type=int, default=20000)
    p.add_argument("--context-tokens", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--mfu", type=float, default=0.5)
    p.add_argument("--bw-util", type=float, default=0.6)
    p.add_argument("--kv-pool-gb", type=float, default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    cfg = load_model_config(args.model_config)
    gpu = GPU_SPECS[args.gpu]
    peak_tflops = _dtype_peak_tflops(gpu, args.dtype)
    weights = weights_memory_bytes(cfg.total_params, args.dtype)
    kv_token = kv_bytes_per_token(cfg, args.kv_dtype)
    pre_flops = prefill_flops(cfg, args.prompt_tokens)
    pre_time = prefill_time_s(cfg, args.prompt_tokens, peak_tflops, args.mfu)
    dec_time = decode_time_per_token_s(
        cfg, args.batch, args.context_tokens, gpu["hbm_bw_tbs"], args.bw_util, args.dtype, args.kv_dtype, args.num_gpus
    )
    ridge = ridge_point_flops_per_byte(peak_tflops, gpu["hbm_bw_tbs"])
    out = {
        "model": cfg.name,
        "gpu": gpu["name"],
        "dtype": args.dtype,
        "kv_dtype": args.kv_dtype,
        "num_gpus": args.num_gpus,
        "projection": args.num_gpus > 1,
        "assumptions": "Idealized; multi-GPU assumes sharded weights/KV and no communication overhead." if args.num_gpus > 1 else "Idealized single-GPU memory/compute model.",
        "weights_bytes": weights,
        "weights_human": human_bytes(weights),
        "min_gpus_for_weights": min_gpus_for_weights(cfg.total_params, args.dtype, gpu["hbm_gb"]),
        "kv_bytes_per_token": kv_token,
        "kv_per_token_human": human_bytes(kv_token),
        "prompt_tokens": args.prompt_tokens,
        "prefill_flops": pre_flops,
        "prefill_peak_tflops_used": peak_tflops,
        "prefill_time_s": pre_time,
        "decode_time_per_token_s": dec_time,
        "decode_tokens_per_s_per_request": 1 / dec_time if dec_time else None,
        "ridge_flops_per_byte": ridge,
    }
    if args.kv_pool_gb is not None:
        out["kv_capacity_tokens"] = kv_capacity_tokens(args.kv_pool_gb * 1e9, cfg, args.kv_dtype)
    if args.json:
        print(json.dumps(out, indent=2))
        return
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
