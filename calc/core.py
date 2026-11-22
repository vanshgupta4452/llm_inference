from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal


DTYPE_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
    "awq4": 0.5,
}

# Reference specs; verify exact SKU before reporting.
GPU_SPECS = {
    "h100-sxm": {
        "name": "NVIDIA H100 SXM 80GB",
        "hbm_gb": 80,
        "hbm_bw_tbs": 3.35,
        "bf16_tflops": 989,
        "fp8_tflops": 1979,
    },
    "h100-pcie": {
        "name": "NVIDIA H100 PCIe 80GB",
        "hbm_gb": 80,
        "hbm_bw_tbs": 2.0,
        "bf16_tflops": 756,
        "fp8_tflops": 1513,
    },
}


@dataclass
class ModelConfig:
    name: str
    total_params: float
    active_params: float
    layers: int
    hidden_size: int
    kv_heads: int | None = None
    head_dim: int | None = None
    num_attention_heads: int | None = None
    attention_type: Literal["gqa", "mha", "mla"] = "gqa"
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None

    @property
    def d_model(self) -> int:
        return self.hidden_size


def weight_bytes_per_param(dtype: str) -> float:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return DTYPE_BYTES[dtype]


def weights_memory_bytes(total_params: float, dtype: str) -> float:
    return total_params * weight_bytes_per_param(dtype)


def min_gpus_for_weights(total_params: float, dtype: str, gpu_hbm_gb: float, usable_fraction: float = 0.9) -> int:
    needed = weights_memory_bytes(total_params, dtype)
    usable = gpu_hbm_gb * 1e9 * usable_fraction
    return max(1, ceil(needed / usable))


def kv_bytes_per_token(cfg: ModelConfig, kv_dtype: str = "bf16") -> float:
    bpe = weight_bytes_per_param(kv_dtype)
    if cfg.attention_type == "mla":
        if cfg.kv_lora_rank is None or cfg.qk_rope_head_dim is None:
            raise ValueError("MLA requires kv_lora_rank and qk_rope_head_dim")
        # Cached latent + RoPE part per token per layer.
        return cfg.layers * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * bpe
    if cfg.kv_heads is None or cfg.head_dim is None:
        raise ValueError("GQA/MHA requires kv_heads and head_dim")
    return 2 * cfg.layers * cfg.kv_heads * cfg.head_dim * bpe


def kv_capacity_tokens(kv_pool_bytes: float, cfg: ModelConfig, kv_dtype: str = "bf16") -> float:
    return kv_pool_bytes / kv_bytes_per_token(cfg, kv_dtype)


def prefill_flops(cfg: ModelConfig, prompt_tokens: int, include_attention: bool = True) -> float:
    # Forward FLOPs approx 2 * active_params per token for weight matmuls.
    weight_flops = 2 * cfg.active_params * prompt_tokens
    attn = attention_flops(cfg, prompt_tokens) if include_attention else 0
    return weight_flops + attn


def attention_flops(cfg: ModelConfig, prompt_tokens: int) -> float:
    # Causal attention approx 2 * layers * n^2 * d_model (QK^T + AV), dominant term.
    n = prompt_tokens
    return 2 * cfg.layers * (n ** 2) * cfg.d_model


def prefill_time_s(cfg: ModelConfig, prompt_tokens: int, peak_tflops: float, mfu: float) -> float:
    flops = prefill_flops(cfg, prompt_tokens)
    effective = peak_tflops * 1e12 * mfu
    return flops / effective


def decode_time_per_token_s(
    cfg: ModelConfig,
    batch: int,
    context_tokens: int,
    hbm_bw_tbs: float,
    bw_util: float,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    num_gpus: int = 1,
) -> float:
    """Per generated token per request, memory-bound approximation.

    Single-GPU: reads active weights + KV for batch. Multi-GPU TP idealization:
    weights sharded across GPUs, so each GPU reads active_weight_bytes/num_gpus.
    KV is also sharded in common TP layouts; we apply same sharding for simplicity.
    Communication overhead is NOT included; label multi-GPU results as projection.
    """
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")
    active_weight_bytes = cfg.active_params * weight_bytes_per_param(weight_dtype) / num_gpus
    kv_bytes = kv_bytes_per_token(cfg, kv_dtype) * context_tokens * batch / num_gpus
    bytes_per_step = active_weight_bytes + kv_bytes
    effective_bw = hbm_bw_tbs * 1e12 * bw_util
    step_time = bytes_per_step / effective_bw
    return step_time / batch


def ridge_point_flops_per_byte(peak_tflops: float, hbm_bw_tbs: float) -> float:
    return (peak_tflops * 1e12) / (hbm_bw_tbs * 1e12)
