#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from bench.common import build_prompt_to_token_count, detect_engine, detect_env, load_tokenizer, now_iso, stream_chat_metrics, summarize_numeric, write_json


def req(base_url, model, prompt, max_tokens, timeout, tag):
    try:
        r = stream_chat_metrics(base_url, model, prompt, max_tokens=max_tokens, timeout=timeout)
        r.update({"ok": True, "tag": tag})
        return r
    except Exception as e:
        return {"ok": False, "tag": tag, "error": str(e)}


def main() -> None:
    p = argparse.ArgumentParser(description="Chunked prefill interference test")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--background-concurrency", type=int, default=8)
    p.add_argument("--background-prompt-tokens", type=int, default=256)
    p.add_argument("--background-max-tokens", type=int, default=64)
    p.add_argument("--long-prompt-tokens", type=int, default=20000)
    p.add_argument("--long-max-tokens", type=int, default=1)
    p.add_argument("--duration-s", type=int, default=45)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--server-cmd", default=None)
    args = p.parse_args()

    env = detect_env()
    engine_info = detect_engine(args.base_url) if not args.dry_run else {"skipped": True}
    tok_name = args.tokenizer or args.model
    tokenizer = None if args.dry_run else load_tokenizer(tok_name)
    rows = []
    if args.dry_run:
        rows.append({"dry_run": True})
    else:
        bg_prompt, _ = build_prompt_to_token_count(tokenizer, args.background_prompt_tokens, seed=1)
        long_prompt, _ = build_prompt_to_token_count(tokenizer, args.long_prompt_tokens, seed=2)
        stop_at = time.perf_counter() + args.duration_s
        injected = False
        with ThreadPoolExecutor(max_workers=args.background_concurrency + 2) as ex:
            futs = set()
            # seed background
            for i in range(args.background_concurrency):
                futs.add(ex.submit(req, args.base_url, args.model, bg_prompt, args.background_max_tokens, args.timeout, f"bg-{i}"))
            inject_after = time.perf_counter() + 10
            while futs:
                done = [f for f in futs if f.done()]
                if not done:
                    if (not injected) and time.perf_counter() >= inject_after:
                        futs.add(ex.submit(req, args.base_url, args.model, long_prompt, args.long_max_tokens, args.timeout, "long"))
                        injected = True
                    time.sleep(0.05)
                    continue
                for f in done:
                    futs.remove(f)
                    row = f.result()
                    rows.append(row)
                    if row.get("tag", "").startswith("bg") and time.perf_counter() < stop_at:
                        futs.add(ex.submit(req, args.base_url, args.model, bg_prompt, args.background_max_tokens, args.timeout, row["tag"]))

    bg = [r for r in rows if str(r.get("tag", "")).startswith("bg") and r.get("ok")]
    long = [r for r in rows if r.get("tag") == "long"]
    out = {
        "experiment": "chunked_prefill", "timestamp_utc": now_iso(), "model": args.model, "tokenizer": tok_name,
        "engine": args.engine, "engine_version": engine_info.get("engine_version") if isinstance(engine_info, dict) else None,
        "server_cmd": args.server_cmd, "base_url": args.base_url, "env": env, "engine_info": engine_info, "flags": vars(args),
        "notes": "Compare server with chunked prefill on/off and different chunk sizes. Look for background ITL spikes when long request injected.",
        "background_summary": {"ttft_s": summarize_numeric(bg, "ttft_s"), "decode_itl_s_approx": summarize_numeric(bg, "decode_itl_s_approx")},
        "long_requests": long, "samples": rows,
    }
    fname = f"chunked_prefill_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
