#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], dry_run: bool) -> int:
    print("+", " ".join(cmd))
    if dry_run:
        return 0
    return subprocess.call(cmd)


def main() -> None:
    p = argparse.ArgumentParser(description="Orchestrate benchmark sweeps against an OpenAI-compatible server")
    p.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=None)
    p.add_argument("--output-dir", default="results/raw")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    base = args.base_url or ("http://127.0.0.1:8000" if args.engine == "vllm" else "http://127.0.0.1:30000")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    cmds = [
        [sys.executable, "bench/prefill_sweep.py", "--base-url", base, "--model", args.model, "--engine", args.engine, "--output-dir", args.output_dir],
        [sys.executable, "bench/decode_sweep.py", "--base-url", base, "--model", args.model, "--engine", args.engine, "--output-dir", args.output_dir],
    ]
    if args.dry_run:
        for c in cmds:
            c.append("--dry-run")
    rc = 0
    for c in cmds:
        rc |= run(c, dry_run=False)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
