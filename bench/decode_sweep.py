#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def one_request(base_url, model, prompt, max_tokens, timeout):
    return stream_chat_metrics(base_url, model, prompt, max_tokens=max_tokens, timeout=timeout)


def run_concurrent(base_url, model, prompt, max_tokens, batch, timeout):
    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=batch) as ex:
        futs = [ex.submit(one_request, base_url, model, prompt, max_tokens, timeout) for _ in range(batch)]
        for f in as_completed(futs):
            rows.append(f.result())
    elapsed = time.perf_counter() - t0
    total_completion = sum(r.get("completion_tokens") or 0 for r in rows)
    return rows, elapsed, total_completion


def main() -> None:
    p = argparse.ArgumentParser(description="Decode/ITL sweep vs batch size and context")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--contexts", default="1024,8192")
    p.add_argument("--batches", default="1,2,4,8,16")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=600)
    args = p.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)

    results = []
    for ctx in contexts:
        prompt, actual_ctx = (None, ctx)
        if not args.dry_run:
            prompt, actual_ctx = build_prompt_to_token_count(tokenizer, ctx, seed=ctx)
        for b in batches:
            samples = []
            for r in range(args.repeats):
                if args.dry_run:
                    samples.append({"repeat": r, "batch": b, "target_context_tokens": ctx, "dry_run": True})
                    continue
                rows, elapsed, total_completion = run_concurrent(args.base_url, args.model, prompt, args.max_tokens, b, args.timeout)
                itls = [row.get("decode_itl_s_approx") for row in rows if row.get("decode_itl_s_approx") is not None]
                ttfts = [row.get("ttft_s") for row in rows if row.get("ttft_s") is not None]
                prompt_mismatches = []
                for row in rows:
                    row["target_context_tokens"] = ctx
                    row["actual_context_tokens_local"] = actual_ctx
                    pt = row.get("prompt_tokens")
                    if pt is not None:
                        mm = int(pt) - int(actual_ctx)
                        row["prompt_token_mismatch"] = mm
                        prompt_mismatches.append(mm)
                samples.append({
                    "repeat": r,
                    "batch": b,
                    "target_context_tokens": ctx,
                    "actual_context_tokens_local": actual_ctx,
                    "elapsed_s": elapsed,
                    "total_completion_tokens": total_completion,
                    "aggregate_tokens_per_s": total_completion / elapsed if elapsed > 0 else None,
                    "mean_ttft_s": sum(ttfts) / len(ttfts) if ttfts else None,
                    "mean_decode_itl_s_approx": sum(itls) / len(itls) if itls else None,
                    "mean_prompt_token_mismatch": sum(prompt_mismatches) / len(prompt_mismatches) if prompt_mismatches else None,
                    "per_request": rows,
                })
            results.append({
                "context": ctx,
                "actual_context_tokens_local": actual_ctx,
                "batch": b,
                "samples": samples,
                "summary": {
                    "aggregate_tokens_per_s": summarize_numeric(samples, "aggregate_tokens_per_s"),
                    "mean_decode_itl_s_approx": summarize_numeric(samples, "mean_decode_itl_s_approx"),
                    "mean_ttft_s": summarize_numeric(samples, "mean_ttft_s"),
                    "mean_prompt_token_mismatch": summarize_numeric(samples, "mean_prompt_token_mismatch"),
                },
            })

    out = {
        "experiment": "decode_sweep",
        "timestamp_utc": now_iso(),
        "model": args.model,
        "tokenizer": tok_name,
        "engine": args.engine,
        "base_url": args.base_url,
        "env": env,
        "engine_info": engine_info,
        "flags": vars(args),
        "contexts": contexts,
        "batches": batches,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "notes": "decode_itl_s_approx is total_decode_time/completion_tokens (approx), not true per-token interval. chunk_itl_mean_s is chunk proxy. Compare prompt_tokens(server) vs actual_context_tokens_local.",
        "results": results,
    }
    fname = f"decode_sweep_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
