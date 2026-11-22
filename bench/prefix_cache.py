#!/usr/bin/env python3
from __future__ import annotations

import argparse

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def main() -> None:
    p = argparse.ArgumentParser(description="Prefix caching test: shared long system prompt")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--prefix-tokens", type=int, default=10000)
    p.add_argument("--requests", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--server-cmd", default=None)
    args = p.parse_args()

    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)

    samples = []
    prefix, local_prefix = (None, args.prefix_tokens)
    if not args.dry_run:
        prefix, local_prefix = build_prompt_to_token_count(tokenizer, args.prefix_tokens, seed=999)
    for i in range(args.requests):
        if args.dry_run:
            samples.append({"i": i, "dry_run": True})
            continue
        prompt = prefix + f"\n\nQuestion {i}: Reply with short answer {i}."
        rec = stream_chat_metrics(args.base_url, args.model, prompt, max_tokens=args.max_tokens, timeout=args.timeout)
        rec["i"] = i
        rec["prefix_tokens_local"] = local_prefix
        samples.append(rec)

    out = {
        "experiment": "prefix_cache", "timestamp_utc": now_iso(), "model": args.model, "tokenizer": tok_name,
        "engine": args.engine, "engine_version": engine_info.get("engine_version") if isinstance(engine_info, dict) else None,
        "server_cmd": args.server_cmd, "base_url": args.base_url, "env": env, "engine_info": engine_info, "flags": vars(args),
        "notes": "Run once with prefix caching enabled and once disabled at server; compare TTFT distributions. Same client script for vLLM/SGLang.",
        "summary": {"ttft_s": summarize_numeric(samples, "ttft_s"), "prompt_tokens_server": summarize_numeric(samples, "prompt_tokens_server")},
        "samples": samples,
    }
    fname = f"prefix_cache_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
