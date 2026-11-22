#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import string

from bench.common import detect_env, now_iso, percentile, stream_ttft_itl, write_json


def make_prompt(approx_tokens: int, seed: int) -> str:
    rnd = random.Random(seed)
    # Rough approximation: 1 token ~ 4 chars for random words; good enough for sweep plumbing.
    words = []
    for _ in range(max(8, approx_tokens)):
        w = "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 10)))
        words.append(w)
    return " ".join(words)


def main() -> None:
    p = argparse.ArgumentParser(description="TTFT prefill sweep over prompt lengths")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--lengths", default="512,1024,2048,4096,8192,16000,20000,32000")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    env = detect_env()
    runs = []
    for n in lengths:
        samples = []
        for r in range(args.repeats):
            prompt = make_prompt(n, seed=n * 1000 + r)
            if args.dry_run:
                samples.append({"ttft_s": None, "dry_run": True, "prompt_words": n, "repeat": r})
                continue
            rec = stream_ttft_itl(args.base_url, args.model, prompt, max_tokens=args.max_tokens)
            rec["repeat"] = r
            rec["prompt_len_words"] = n
            samples.append(rec)
        ttfts = [s["ttft_s"] for s in samples if s.get("ttft_s") is not None]
        runs.append({
            "prompt_len_words": n,
            "samples": samples,
            "p50_ttft_s": percentile(ttfts, 50),
            "p99_ttft_s": percentile(ttfts, 99),
        })
    out = {
        "experiment": "prefill_sweep",
        "timestamp_utc": now_iso(),
        "model": args.model,
        "engine": args.engine,
        "base_url": args.base_url,
        "env": env,
        "lengths": lengths,
        "repeats": args.repeats,
        "max_tokens": args.max_tokens,
        "runs": runs,
    }
    fname = f"prefill_sweep_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
