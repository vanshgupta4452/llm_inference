#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import random
import string
import time

import requests

from bench.common import detect_env, now_iso, percentile, write_json


def make_prompt(words: int, seed: int) -> str:
    rnd = random.Random(seed)
    return " ".join("".join(rnd.choice(string.ascii_lowercase) for _ in range(5)) for _ in range(words))


async def one_request(session, base_url, model, prompt, max_tokens):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0, "stream": True}
    t0 = time.perf_counter()
    ttft = None
    times = []
    with session.post(url, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                times.append(now)
    t1 = time.perf_counter()
    itls = [times[i] - times[i - 1] for i in range(1, len(times))]
    return {"ttft_s": ttft, "total_s": t1 - t0, "output_tokens": len(times), "itl_mean_s": sum(itls) / len(itls) if itls else None, "itls_s": itls}


async def run_batch(base_url, model, prompt, max_tokens, batch):
    import requests as _r
    loop = asyncio.get_running_loop()
    sess = _r.Session()
    tasks = [loop.run_in_executor(None, lambda i=i: asyncio.run(one_request_sync(sess, base_url, model, prompt, max_tokens))) for i in range(batch)]
    # simpler: use threads via to_thread of sync function
    return await asyncio.gather(*tasks)


def one_request_sync(session, base_url, model, prompt, max_tokens):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0, "stream": True}
    t0 = time.perf_counter()
    ttft = None
    times = []
    with session.post(url, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                times.append(now)
    t1 = time.perf_counter()
    itls = [times[i] - times[i - 1] for i in range(1, len(times))]
    return {"ttft_s": ttft, "total_s": t1 - t0, "output_tokens": len(times), "itl_mean_s": sum(itls) / len(itls) if itls else None}


def main() -> None:
    p = argparse.ArgumentParser(description="Decode/ITL sweep vs batch size and context")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--contexts", default="1024,8192,20000")
    p.add_argument("--batches", default="1,2,4,8,16,32,64")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    env = detect_env()
    results = []
    sess = requests.Session()
    for ctx in contexts:
        prompt = make_prompt(ctx, seed=ctx)
        for b in batches:
            samples = []
            for r in range(args.repeats):
                if args.dry_run:
                    samples.append({"dry_run": True, "batch": b, "context": ctx, "repeat": r})
                    continue
                t0 = time.perf_counter()
                rows = [one_request_sync(sess, args.base_url, args.model, prompt, args.max_tokens) for _ in range(b)]
                elapsed = time.perf_counter() - t0
                total_tokens = sum(x.get("output_tokens", 0) for x in rows)
                itls = [x["itl_mean_s"] for x in rows if x.get("itl_mean_s") is not None]
                samples.append({
                    "repeat": r, "batch": b, "context": ctx, "elapsed_s": elapsed,
                    "total_output_tokens": total_tokens,
                    "tokens_per_s": total_tokens / elapsed if elapsed else None,
                    "mean_itl_s": sum(itls) / len(itls) if itls else None,
                    "per_request": rows,
                })
            vals = [s["mean_itl_s"] for s in samples if s.get("mean_itl_s") is not None]
            tps = [s["tokens_per_s"] for s in samples if s.get("tokens_per_s") is not None]
            results.append({"context": ctx, "batch": b, "samples": samples, "p50_itl_s": percentile(vals, 50), "p50_tokens_per_s": percentile(tps, 50)})
    out = {
        "experiment": "decode_sweep", "timestamp_utc": now_iso(), "model": args.model,
        "engine": args.engine, "env": env, "contexts": contexts, "batches": batches,
        "max_tokens": args.max_tokens, "repeats": args.repeats, "results": results,
    }
    fname = f"decode_sweep_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
