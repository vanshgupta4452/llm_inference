#!/usr/bin/env python3
from __future__ import annotations

import argparse

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json
from calc.cli import load_model_config
from calc.core import prefill_flops


def main() -> None:
    p = argparse.ArgumentParser(description="TTFT prefill sweep over token-targeted prompt lengths")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--model-config", default=None, help="Model config JSON for FLOPs/MFU calculation")
    p.add_argument("--peak-tflops", type=float, default=None, help="Peak TFLOPS for MFU calc")
    p.add_argument("--engine", default="vllm")
    p.add_argument("--lengths", default="512,1024,2048,4096,8192,16000,20000")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0, help="Discarded warmup requests per length")
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--min-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--server-cmd", default=None)
    args = p.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)
    model_cfg = load_model_config(args.model_config) if args.model_config else None

    runs = []
    for n in lengths:
        samples = []
        warmups = []
        extra = {}
        if args.ignore_eos:
            extra["ignore_eos"] = True
        if args.min_tokens is not None:
            extra["min_tokens"] = args.min_tokens
        for w in range(args.warmup):
            if args.dry_run:
                warmups.append({"warmup": w, "target_prompt_tokens": n, "dry_run": True})
                continue
            prompt, _ = build_prompt_to_token_count(tokenizer, n, seed=n * 1000 + 900 + w)
            warmups.append(stream_chat_metrics(args.base_url, args.model, prompt, max_tokens=args.max_tokens, temperature=args.temperature, timeout=args.timeout, extra=extra or None) | {"warmup": w, "target_prompt_tokens": n})
        for r in range(args.repeats):
            if args.dry_run:
                rec = {"repeat": r, "target_prompt_tokens": n, "dry_run": True}
                samples.append(rec)
                continue
            prompt, local_tokens = build_prompt_to_token_count(tokenizer, n, seed=n * 1000 + r)
            rec = stream_chat_metrics(args.base_url, args.model, prompt, max_tokens=args.max_tokens, temperature=args.temperature, timeout=args.timeout, extra=extra or None)
            rec.update({"repeat": r, "target_prompt_tokens": n, "prompt_tokens_local": local_tokens})
            pt = rec.get("prompt_tokens_server")
            if pt is not None:
                rec["prompt_token_mismatch_server_minus_local"] = int(pt) - int(local_tokens)
                rec["prompt_token_mismatch_server_minus_target"] = int(pt) - int(n)
            if model_cfg and pt and rec.get("ttft_s"):
                flops = prefill_flops(model_cfg, int(pt))
                rec["prefill_flops_est"] = flops
                rec["achieved_tflops"] = flops / rec["ttft_s"] / 1e12
                if args.peak_tflops:
                    rec["mfu"] = rec["achieved_tflops"] / args.peak_tflops
            samples.append(rec)
        runs.append({
            "target_prompt_tokens": n,
            "warmups": warmups,
            "samples": samples,
            "summary": {
                "ttft_s": summarize_numeric(samples, "ttft_s"),
                "total_s": summarize_numeric(samples, "total_s"),
                "prompt_tokens_server": summarize_numeric(samples, "prompt_tokens_server"),
                "prompt_token_mismatch_server_minus_target": summarize_numeric(samples, "prompt_token_mismatch_server_minus_target"),
                "achieved_tflops": summarize_numeric(samples, "achieved_tflops"),
                "mfu": summarize_numeric(samples, "mfu"),
            },
        })
    out = {
        "experiment": "prefill_sweep", "timestamp_utc": now_iso(), "model": args.model, "tokenizer": tok_name,
        "model_config": args.model_config, "peak_tflops": args.peak_tflops,
        "engine": args.engine, "engine_version": engine_info.get("engine_version") if isinstance(engine_info, dict) else None,
        "server_cmd": args.server_cmd, "base_url": args.base_url, "env": env, "engine_info": engine_info, "flags": vars(args),
        "lengths": lengths, "repeats": args.repeats, "max_tokens": args.max_tokens,
        "notes": "Use prompt_tokens_server for actual prefill length. MFU computed only when --model-config and --peak-tflops provided; uses prefill_flops_est/TTFT/peak.",
        "runs": runs,
    }
    fname = f"prefill_sweep_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
