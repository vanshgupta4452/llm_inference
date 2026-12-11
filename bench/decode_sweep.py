#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def one_request(base_url, model, prompt, max_tokens, timeout, temperature=0.0, extra=None):
    return stream_chat_metrics(base_url, model, prompt, max_tokens=max_tokens, temperature=temperature, timeout=timeout, extra=extra)


def run_concurrent(base_url, model, prompt, max_tokens, batch, timeout, temperature=0.0, extra=None):
    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=batch) as ex:
        futs = [ex.submit(one_request, base_url, model, prompt, max_tokens, timeout, temperature, extra) for _ in range(batch)]
        for f in as_completed(futs):
            rows.append(f.result())
    elapsed = time.perf_counter() - t0
    total_completion = sum(r.get("completion_tokens_server") or 0 for r in rows)
    return rows, elapsed, total_completion


def main() -> None:
    p = argparse.ArgumentParser(description="Concurrent decode sweep vs batch size and context")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--contexts", default="1024,8192")
    p.add_argument("--batches", default="1,2,4,8,16")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--min-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--server-cmd", default=None)
    args = p.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)

    results = []
    for ctx in contexts:
        extra = {}
        if args.ignore_eos:
            extra["ignore_eos"] = True
        if args.min_tokens is not None:
            extra["min_tokens"] = args.min_tokens
        extra = extra or None
        for b in batches:
            samples = []
            warmups = []
            for w in range(args.warmup):
                if args.dry_run:
                    warmups.append({"warmup": w, "batch": b, "target_context_tokens": ctx, "dry_run": True})
                    continue
                prompt, local_ctx = build_prompt_to_token_count(tokenizer, ctx, seed=ctx * 1000 + 900 + w)
                rows, elapsed, total_completion = run_concurrent(args.base_url, args.model, prompt, args.max_tokens, b, args.timeout, args.temperature, extra)
                warmups.append({"warmup": w, "batch": b, "target_context_tokens": ctx, "prompt_tokens_local": local_ctx, "elapsed_s": elapsed, "total_completion_tokens_server": total_completion, "aggregate_tokens_per_s": total_completion / elapsed if elapsed > 0 else None})
            for r in range(args.repeats):
                if args.dry_run:
                    samples.append({"repeat": r, "batch": b, "target_context_tokens": ctx, "dry_run": True})
                    continue
                # unique seed per repeat to avoid prefix-cache contamination
                prompt, local_ctx = build_prompt_to_token_count(tokenizer, ctx, seed=ctx * 1000 + r)
                rows, elapsed, total_completion = run_concurrent(args.base_url, args.model, prompt, args.max_tokens, b, args.timeout, args.temperature, extra)
                itls = [row.get("decode_itl_s_approx") for row in rows if row.get("decode_itl_s_approx") is not None]
                ttfts = [row.get("ttft_s") for row in rows if row.get("ttft_s") is not None]
                for row in rows:
                    row["target_context_tokens"] = ctx
                    row["prompt_tokens_local"] = local_ctx
                    pt = row.get("prompt_tokens_server")
                    if pt is not None:
                        row["prompt_token_mismatch_server_minus_target"] = int(pt) - int(ctx)
                samples.append({
                    "repeat": r, "batch": b, "target_context_tokens": ctx, "prompt_tokens_local": local_ctx,
                    "elapsed_s": elapsed, "total_completion_tokens_server": total_completion,
                    "aggregate_tokens_per_s": total_completion / elapsed if elapsed > 0 else None,
                    "mean_ttft_s": sum(ttfts) / len(ttfts) if ttfts else None,
                    "mean_decode_itl_s_approx": sum(itls) / len(itls) if itls else None,
                    "itl_note": "decode_itl_s_approx is aggregate decode time / completion tokens; not true per-token interval",
                    "per_request": rows,
                })
            results.append({
                "context": ctx, "batch": b, "warmups": warmups, "samples": samples,
                "summary": {
                    "aggregate_tokens_per_s": summarize_numeric(samples, "aggregate_tokens_per_s"),
                    "mean_decode_itl_s_approx": summarize_numeric(samples, "mean_decode_itl_s_approx"),
                    "mean_ttft_s": summarize_numeric(samples, "mean_ttft_s"),
                },
            })

    out = {
        "experiment": "decode_sweep",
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
        "contexts": contexts, "batches": batches, "max_tokens": args.max_tokens, "repeats": args.repeats,
        "notes": "Throughput uses server-reported completion_tokens. decode_itl_s_approx is estimate, not measured per-token ITL/TPOT. Check prompt_tokens_server vs target context.",
        "results": results,
    }
    fname = f"decode_sweep_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
