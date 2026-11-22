#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bench.common import detect_engine, detect_env, now_iso, write_json


def run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> None:
    p = argparse.ArgumentParser(description="Run bounded benchmark sweeps against an already-running OpenAI-compatible server")
    p.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--output-dir", default="results/raw")
    p.add_argument("--smoke", action="store_true", help="Use small bounded sweep for first paid run")
    p.add_argument("--dry-run", action="store_true", help="Do not hit server; write dry-run JSON")
    p.add_argument("--prefill-lengths", default=None)
    p.add_argument("--decode-contexts", default=None)
    p.add_argument("--decode-batches", default=None)
    p.add_argument("--server-cmd", default=None, help="Record exact server launch command/settings for reproducibility")
    args = p.parse_args()
    base = args.base_url or ("http://127.0.0.1:8000" if args.engine == "vllm" else "http://127.0.0.1:30000")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.smoke:
        prefill_lengths = args.prefill_lengths or "512,2048"
        decode_contexts = args.decode_contexts or "1024"
        decode_batches = args.decode_batches or "1,2,4"
        prefill_repeats = "2"
        decode_repeats = "1"
        max_tokens = "32"
    else:
        prefill_lengths = args.prefill_lengths or "512,1024,2048,4096,8192,16000,20000"
        decode_contexts = args.decode_contexts or "1024,8192,20000"
        decode_batches = args.decode_batches or "1,2,4,8,16,32"
        prefill_repeats = "5"
        decode_repeats = "3"
        max_tokens = "128"

    meta = {
        "experiment": "run_sweep",
        "timestamp_utc": now_iso(),
        "engine": args.engine,
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "base_url": base,
        "smoke": args.smoke,
        "dry_run": args.dry_run,
        "server_cmd": args.server_cmd,
        "env": detect_env(),
        "engine_info": detect_engine(base) if not args.dry_run else {"skipped": True},
        "flags": vars(args),
        "planned": {
            "prefill_lengths": prefill_lengths, "decode_contexts": decode_contexts,
            "decode_batches": decode_batches, "prefill_repeats": prefill_repeats,
            "decode_repeats": decode_repeats, "max_tokens": max_tokens,
        },
    }
    meta_name = f"run_meta_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{meta_name}", meta)
    print(f"wrote {meta_name}", flush=True)

    cmds = [
        [sys.executable, "bench/prefill_sweep.py", "--base-url", base, "--model", args.model, "--engine", args.engine,
         "--output-dir", args.output_dir, "--lengths", prefill_lengths, "--repeats", prefill_repeats, "--max-tokens", "1"],
        [sys.executable, "bench/decode_sweep.py", "--base-url", base, "--model", args.model, "--engine", args.engine,
         "--output-dir", args.output_dir, "--contexts", decode_contexts, "--batches", decode_batches,
         "--repeats", decode_repeats, "--max-tokens", max_tokens],
    ]
    for c in cmds:
        if args.tokenizer:
            c += ["--tokenizer", args.tokenizer]
        if args.dry_run:
            c += ["--dry-run"]

    if args.dry_run:
        print("DRY RUN: no server calls will be made; dry-run JSON files will be written.", flush=True)
    rc = 0
    for c in cmds:
        rc |= run(c)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
