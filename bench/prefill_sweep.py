#!/usr/bin/env python3
from __future__ import annotations

import argparse

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def main() -> None:
    p = argparse.ArgumentParser(description="TTFT prefill sweep over token-targeted prompt lengths")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--lengths", default="512,1024,2048,4096,8192,16000,20000")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--server-cmd", default=None, help="Exact server launch command/settings for traceability")
    args = p.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)

    runs = []
    for n in lengths:
        samples = []
        for r in range(args.repeats):
            if args.dry_run:
                samples.append({"repeat": r, "target_prompt_tokens": n, "dry_run": True})
                continue
            prompt, local_tokens = build_prompt_to_token_count(tokenizer, n, seed=n * 1000 + r)
            rec = stream_chat_metrics(args.base_url, args.model, prompt, max_tokens=args.max_tokens, timeout=args.timeout)
            rec.update({"repeat": r, "target_prompt_tokens": n, "prompt_tokens_local": local_tokens})
            pt = rec.get("prompt_tokens_server")
            if pt is not None:
                rec["prompt_token_mismatch_server_minus_local"] = int(pt) - int(local_tokens)
                rec["prompt_token_mismatch_server_minus_target"] = int(pt) - int(n)
            samples.append(rec)
        runs.append({
            "target_prompt_tokens": n,
            "samples": samples,
            "summary": {
                "ttft_s": summarize_numeric(samples, "ttft_s"),
                "total_s": summarize_numeric(samples, "total_s"),
                "prompt_tokens_server": summarize_numeric(samples, "prompt_tokens_server"),
                "prompt_token_mismatch_server_minus_target": summarize_numeric(samples, "prompt_token_mismatch_server_minus_target"),
            },
        })
    out = {
        "experiment": "prefill_sweep",
        "timestamp_utc": now_iso(),
        "model": args.model,
        "tokenizer": tok_name,
        "engine": args.engine,
        "engine_version": engine_info.get("engine_version") if isinstance(engine_info, dict) else None,
        "server_cmd": args.server_cmd,
        "base_url": args.base_url,
        "env": env,
        "engine_info": engine_info,
        "flags": vars(args),
        "lengths": lengths,
        "repeats": args.repeats,
        "max_tokens": args.max_tokens,
        "notes": "Use prompt_tokens_server for actual prefill length; prompt_tokens_local is pre-send tokenizer estimate. Chat template may add tokens. Verify 20k case via prompt_tokens_server.",
        "runs": runs,
    }
    fname = f"prefill_sweep_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
