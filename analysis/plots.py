#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_jsons(pattern: str):
    for p in glob.glob(pattern):
        try:
            obj = json.loads(Path(p).read_text())
            obj["_source"] = p
            yield obj
        except Exception:
            pass


def main() -> None:
    p = argparse.ArgumentParser(description="Generate basic plots from raw benchmark JSON")
    p.add_argument("--raw-dir", default="results/raw")
    p.add_argument("--out-dir", default="results/plots")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Prefill TTFT vs prompt length
    pre_rows = []
    for obj in load_jsons(f"{args.raw_dir}/prefill_sweep_*.json"):
        for run in obj.get("runs", []):
            s = run.get("summary", {}).get("ttft_s", {})
            pre_rows.append({"model": obj.get("model"), "engine": obj.get("engine"), "x": run.get("target_prompt_tokens", run.get("prompt_len_words")), "p50": s.get("p50", run.get("p50_ttft_s"))})
    if pre_rows:
        df = pd.DataFrame(pre_rows).dropna(subset=["x", "p50"])
        plt.figure(figsize=(7,4))
        for (model, engine), g in df.groupby(["model", "engine"]):
            g = g.sort_values("x")
            plt.plot(g["x"], g["p50"], marker="o", label=f"{model}|{engine}")
        plt.xlabel("Prompt tokens (target)"); plt.ylabel("P50 TTFT (s)"); plt.title("Prefill TTFT vs prompt length"); plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(out / "prefill_ttft.png", dpi=160); plt.close()

    # Decode throughput/ITL vs batch
    dec_rows = []
    for obj in load_jsons(f"{args.raw_dir}/decode_sweep_*.json"):
        for run in obj.get("results", []):
            st = run.get("summary", {}).get("aggregate_tokens_per_s", {})
            si = run.get("summary", {}).get("mean_decode_itl_s_approx", {})
            dec_rows.append({"model": obj.get("model"), "engine": obj.get("engine"), "batch": run.get("batch"), "ctx": run.get("context"), "tps": st.get("p50"), "itl": si.get("p50")})
    if dec_rows:
        df = pd.DataFrame(dec_rows).dropna(subset=["batch"])
        plt.figure(figsize=(7,4))
        for (model, engine, ctx), g in df.groupby(["model", "engine", "ctx"]):
            g = g.sort_values("batch").dropna(subset=["tps"])
            if len(g):
                plt.plot(g["batch"], g["tps"], marker="o", label=f"{model}|{engine}|ctx{ctx}")
        plt.xlabel("Batch/concurrency"); plt.ylabel("P50 aggregate tok/s"); plt.title("Decode throughput vs batch"); plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(out / "decode_tps.png", dpi=160); plt.close()

        plt.figure(figsize=(7,4))
        for (model, engine, ctx), g in df.groupby(["model", "engine", "ctx"]):
            g = g.sort_values("batch").dropna(subset=["itl"])
            if len(g):
                plt.plot(g["batch"], g["itl"], marker="o", label=f"{model}|{engine}|ctx{ctx}")
        plt.xlabel("Batch/concurrency"); plt.ylabel("P50 decode ITL approx (s)"); plt.title("Decode ITL approx vs batch (ESTIMATE)"); plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(out / "decode_itl_approx.png", dpi=160); plt.close()

    print(f"plots written to {out}")


if __name__ == "__main__":
    main()
