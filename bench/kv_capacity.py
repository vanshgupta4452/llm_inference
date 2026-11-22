#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def one_request(base_url, model, prompt, max_tokens, timeout):
    try:
        return {"ok": True, **stream_chat_metrics(base_url, model, prompt, max_tokens=max_tokens, timeout=timeout)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def main() -> None:
    p = argparse.ArgumentParser(description="KV capacity/concurrency probe with long prompts")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--target-prompt-tokens", type=int, default=20000)
    p.add_argument("--concurrencies", default="1,2,4,8,16,32")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--server-cmd", default=None)
    args = p.parse_args()

    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)

    runs = []
    for c in concs:
        samples = []
        for r in range(args.repeats):
            if args.dry_run:
                samples.append({"repeat": r, "concurrency": c, "target_prompt_tokens": args.target_prompt_tokens, "dry_run": True})
                continue
            prompt, local = build_prompt_to_token_count(tokenizer, args.target_prompt_tokens, seed=args.target_prompt_tokens * 100 + r)
            t0 = time.perf_counter()
            rows = []
            with ThreadPoolExecutor(max_workers=c) as ex:
                futs = [ex.submit(one_request, args.base_url, args.model, prompt, args.max_tokens, args.timeout) for _ in range(c)]
                for f in as_completed(futs):
                    rows.append(f.result())
            elapsed = time.perf_counter() - t0
            oks = [x for x in rows if x.get("ok")]
            errs = [x for x in rows if not x.get("ok")]
            ttfts = [x["ttft_s"] for x in oks if x.get("ttft_s") is not None]
            samples.append({
                "repeat": r, "concurrency": c, "target_prompt_tokens": args.target_prompt_tokens,
                "prompt_tokens_local": local, "elapsed_s": elapsed,
                "success": len(oks), "errors": len(errs),
                "error_messages": [e.get("error") for e in errs[:5]],
                "mean_ttft_s": sum(ttfts) / len(ttfts) if ttfts else None,
                "per_request": rows,
            })
        runs.append({"concurrency": c, "samples": samples, "summary": {"success": summarize_numeric(samples, "success"), "mean_ttft_s": summarize_numeric(samples, "mean_ttft_s")}})

    out = {
        "experiment": "kv_capacity", "timestamp_utc": now_iso(), "model": args.model, "tokenizer": tok_name,
        "engine": args.engine, "engine_version": engine_info.get("engine_version") if isinstance(engine_info, dict) else None,
        "server_cmd": args.server_cmd, "base_url": args.base_url, "env": env, "engine_info": engine_info, "flags": vars(args),
        "notes": "Ramp concurrency for fixed long prompt. Watch errors/preemption/OOM in server logs; success drop or TTFT spike indicates KV pressure.",
        "runs": runs,
    }
    fname = f"kv_capacity_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
