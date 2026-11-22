#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def one_request(base_url, model, prompt, max_tokens, timeout, idx):
    t_submit = time.perf_counter()
    try:
        rec = stream_chat_metrics(base_url, model, prompt, max_tokens=max_tokens, timeout=timeout)
        rec.update({"ok": True, "idx": idx, "submit_t": t_submit})
        return rec
    except Exception as e:
        return {"ok": False, "idx": idx, "submit_t": t_submit, "error": str(e)}


def main() -> None:
    p = argparse.ArgumentParser(description="Request-rate load test for throughput-latency curve")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--rates", default="0.5,1,2,4")
    p.add_argument("--duration-s", type=int, default=60)
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--server-cmd", default=None)
    args = p.parse_args()

    rates = [float(x) for x in args.rates.split(",") if x.strip()]
    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)
    prompt, local_prompt = (None, args.prompt_tokens)
    if not args.dry_run:
        prompt, local_prompt = build_prompt_to_token_count(tokenizer, args.prompt_tokens, seed=1234)

    runs = []
    for rate in rates:
        if args.dry_run:
            runs.append({"rate_rps": rate, "dry_run": True})
            continue
        interval = 1.0 / rate if rate > 0 else 0
        t_end = time.perf_counter() + args.duration_s
        rows = []
        idx = 0
        with ThreadPoolExecutor(max_workers=max(4, int(rate * 10) + 4)) as ex:
            futs = []
            next_t = time.perf_counter()
            while time.perf_counter() < t_end:
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(min(0.005, next_t - now))
                    continue
                futs.append(ex.submit(one_request, args.base_url, args.model, prompt, args.max_tokens, args.timeout, idx))
                idx += 1
                next_t += interval
            for f in as_completed(futs):
                rows.append(f.result())
        oks = [r for r in rows if r.get("ok")]
        ttfts = [r["ttft_s"] for r in oks if r.get("ttft_s") is not None]
        totals = [r["total_s"] for r in oks if r.get("total_s") is not None]
        itls = [r["decode_itl_s_approx"] for r in oks if r.get("decode_itl_s_approx") is not None]
        comp = sum(r.get("completion_tokens_server") or 0 for r in oks)
        wall = args.duration_s
        runs.append({
            "rate_rps": rate, "duration_s": args.duration_s, "num_requests": len(rows), "success": len(oks),
            "errors": len(rows) - len(oks), "completion_tokens_server_total": comp,
            "aggregate_tokens_per_s": comp / wall if wall > 0 else None,
            "summary": {"ttft_s": summarize_numeric(oks, "ttft_s"), "total_s": summarize_numeric(oks, "total_s"),
                        "decode_itl_s_approx": summarize_numeric(oks, "decode_itl_s_approx")},
            "per_request": rows,
        })

    out = {
        "experiment": "load_test", "timestamp_utc": now_iso(), "model": args.model, "tokenizer": tok_name,
        "engine": args.engine, "engine_version": engine_info.get("engine_version") if isinstance(engine_info, dict) else None,
        "server_cmd": args.server_cmd, "base_url": args.base_url, "env": env, "engine_info": engine_info, "flags": vars(args),
        "prompt_tokens_local": local_prompt,
        "notes": "Open-loop rate sweep. decode_itl_s_approx is estimate. Use P50/P99 TTFT and total latency for saturation point.",
        "runs": runs,
    }
    fname = f"load_test_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
