#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def load_jsons(pattern: str) -> list[dict]:
    out = []
    for p in glob.glob(pattern):
        try:
            out.append(json.loads(Path(p).read_text()))
        except Exception:
            pass
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize raw benchmark JSON into tables")
    p.add_argument("--raw-dir", default="results/raw")
    p.add_argument("--out", default="results/plots/summary.csv")
    args = p.parse_args()

    rows = []
    for obj in load_jsons(f"{args.raw_dir}/prefill_sweep_*.json"):
        for run in obj.get("runs", []):
            rows.append({
                "experiment": "prefill", "model": obj.get("model"), "engine": obj.get("engine"),
                "prompt_len_words": run.get("prompt_len_words"), "p50_ttft_s": run.get("p50_ttft_s"), "p99_ttft_s": run.get("p99_ttft_s"),
            })
    for obj in load_jsons(f"{args.raw_dir}/decode_sweep_*.json"):
        for run in obj.get("results", []):
            rows.append({
                "experiment": "decode", "model": obj.get("model"), "engine": obj.get("engine"),
                "context": run.get("context"), "batch": run.get("batch"),
                "p50_itl_s": run.get("p50_itl_s"), "p50_tokens_per_s": run.get("p50_tokens_per_s"),
            })
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} rows={len(df)}")


if __name__ == "__main__":
    main()
