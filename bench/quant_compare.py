#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from bench.common import detect_env, now_iso, write_json


def main() -> None:
    p = argparse.ArgumentParser(description="Quantization comparison orchestrator (runs same prefill/decode against different server endpoints/configs)")
    p.add_argument("--model", required=True)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--variants", required=True, help="JSON file: [{name,base_url,server_cmd,dtype,kv_cache_dtype}]")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    variants = __import__("json").loads(Path(args.variants).read_text())
    env = detect_env()
    runs = []
    for v in variants:
        cmd = [sys.executable, "scripts/run_sweep.py", "--engine", args.engine, "--model", args.model,
               "--base-url", v["base_url"], "--output-dir", args.output_dir, "--server-cmd", v.get("server_cmd", "")]
        if args.tokenizer:
            cmd += ["--tokenizer", args.tokenizer]
        if args.smoke:
            cmd += ["--smoke"]
        if args.dry_run:
            cmd += ["--dry-run"]
        print("+", " ".join(cmd), flush=True)
        rc = subprocess.call(cmd)
        runs.append({"variant": v, "rc": rc})
    out = {"experiment": "quant_compare", "timestamp_utc": now_iso(), "model": args.model, "engine": args.engine, "env": env, "flags": vars(args), "runs": runs,
           "notes": "Start each variant server separately with recorded settings; this script only runs sweeps against provided endpoints. Compare speed/memory/KV headroom; add quality checks separately."}
    fname = f"quant_compare_{args.engine}_{args.model.replace('/', '_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{fname}", out)
    print(fname)


if __name__ == "__main__":
    main()
