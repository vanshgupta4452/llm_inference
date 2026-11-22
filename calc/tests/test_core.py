import math

from calc.core import (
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


def test_workshop_1t_dense_example():
    cfg = ModelConfig(
        name="1T-dense-idealized",
        total_params=1e12,
        active_params=1e12,
        layers=96,
        hidden_size=8192,
        kv_heads=64,
        head_dim=128,
        attention_type="gqa",
    )
    weights = weights_memory_bytes(cfg.total_params, "bf16")
    assert math.isclose(weights, 2e12, rel_tol=0, abs_tol=1)
    assert min_gpus_for_weights(cfg.total_params, "bf16", 80, usable_fraction=1.0) == 25
    # Single-GPU memory-bound idealized read: 2TB / 3.35TB/s ~= 0.597s/token.
    t1 = decode_time_per_token_s(cfg, batch=1, context_tokens=1, hbm_bw_tbs=3.35, bw_util=1.0, weight_dtype="bf16", num_gpus=1)
    assert 0.55 < t1 < 0.65
    # Workshop idealized 25-GPU sharded read: ~24ms/token (no comm overhead; projection).
    t25 = decode_time_per_token_s(cfg, batch=1, context_tokens=1, hbm_bw_tbs=3.35, bw_util=1.0, weight_dtype="bf16", num_gpus=25)
    assert 0.022 < t25 < 0.026


def test_workshop_kv_per_token_reference():
    cfg = ModelConfig("workshop-ref", 1, 1, 61, 8192, 64, 128)
    kv = kv_bytes_per_token(cfg, "bf16")
    assert kv == 2 * 61 * 64 * 128 * 2
    assert math.isclose(kv / (1024 * 1024), 1.90625, rel_tol=1e-9)


def test_llama8b_predictions():
    cfg = ModelConfig("llama-3.1-8b", 8e9, 8e9, 32, 4096, 8, 128)
    assert math.isclose(weights_memory_bytes(8e9, "bf16"), 16e9)
    kv = kv_bytes_per_token(cfg, "bf16")
    assert kv == 2 * 32 * 8 * 128 * 2
    assert math.isclose(kv / 1024, 128.0)
    assert math.isclose(kv * 20000 / (1024 ** 3), 2.44140625, rel_tol=1e-6)
    pre = prefill_flops(cfg, 20000)
    expected = 2 * 8e9 * 20000 + 2 * 32 * (20000 ** 2) * 4096
    assert math.isclose(pre, expected)
    assert 4.0e14 < pre < 4.7e14


def test_prefill_time_and_ridge():
    cfg = ModelConfig("m", 8e9, 8e9, 32, 4096, 8, 128)
    t = prefill_time_s(cfg, 20000, GPU_SPECS["h100-sxm"]["bf16_tflops"], mfu=0.5)
    assert 0.7 < t < 1.3
    ridge = ridge_point_flops_per_byte(989, 3.35)
    assert 290 < ridge < 300


def test_decode_batch1_ceiling():
    cfg = ModelConfig("m", 8e9, 8e9, 32, 4096, 8, 128)
    t = decode_time_per_token_s(cfg, batch=1, context_tokens=1, hbm_bw_tbs=3.35, bw_util=1.0)
    assert 0.0045 < t < 0.0051


def test_mla_kv():
    cfg = ModelConfig(
        name="deepseek-v2-lite-mla",
        total_params=16e9,
        active_params=2.4e9,
        layers=27,
        hidden_size=2048,
        attention_type="mla",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    kv = kv_bytes_per_token(cfg, "bf16")
    assert kv == 27 * (512 + 64) * 2
    assert math.isclose(kv / 1024, 30.375, rel_tol=1e-6)


def test_kv_capacity():
    cfg = ModelConfig("m", 8e9, 8e9, 32, 4096, 8, 128)
    cap = kv_capacity_tokens(10 * 1024**3, cfg, "bf16")
    assert cap > 0
