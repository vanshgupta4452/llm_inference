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
            obj = json.loads(Path(p).read_text())
            obj["_source"] = p
            out.append(obj)
        except Exception:
            pass
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize raw benchmark JSON into CSV")
    p.add_argument("--raw-dir", default="results/raw")
    p.add_argument("--out", default="results/plots/summary.csv")
    args = p.parse_args()

    rows = []
    for obj in load_jsons(f"{args.raw_dir}/prefill_sweep_*.json"):
        for run in obj.get("runs", []):
            s = run.get("summary", {}).get("ttft_s", {})
            rows.append({
                "source": obj.get("_source"), "experiment": "prefill", "model": obj.get("model"), "engine": obj.get("engine"),
                "target_prompt_tokens": run.get("target_prompt_tokens", run.get("prompt_len_words")),
                "p50_ttft_s": s.get("p50", run.get("p50_ttft_s")),
                "p99_ttft_s": s.get("p99", run.get("p99_ttft_s")),
                "n": s.get("n"),
            })
    for obj in load_jsons(f"{args.raw_dir}/decode_sweep_*.json"):
        for run in obj.get("results", []):
            s_itl = run.get("summary", {}).get("mean_decode_itl_s_approx", {})
            s_tps = run.get("summary", {}).get("aggregate_tokens_per_s", {})
            rows.append({
                "source": obj.get("_source"), "experiment": "decode", "model": obj.get("model"), "engine": obj.get("engine"),
                "context": run.get("actual_context_tokens", run.get("context")), "batch": run.get("batch"),
                "p50_decode_itl_s_approx": s_itl.get("p50", run.get("p50_itl_s")),
                "p50_aggregate_tokens_per_s": s_tps.get("p50", run.get("p50_tokens_per_s")),
                "n": s_itl.get("n", s_tps.get("n")),
            })
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} rows={len(df)}")


if __name__ == "__main__":
    main()
