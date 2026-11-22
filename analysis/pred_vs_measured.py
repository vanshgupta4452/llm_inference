#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description="Compare predictions.csv to measured prefill/decode summaries")
    p.add_argument("--predictions", default="results/predictions.csv")
    p.add_argument("--summary", default="results/plots/summary.csv")
    p.add_argument("--out", default="results/plots/pred_vs_measured.csv")
    args = p.parse_args()
    pred = pd.read_csv(args.predictions) if Path(args.predictions).exists() else pd.DataFrame()
    meas = pd.read_csv(args.summary) if Path(args.summary).exists() else pd.DataFrame()
    # Simple join on model; detailed per-metric comparison should be done in notebook/report.
    out = meas.copy()
    if not pred.empty and "model" in pred.columns and "model" in out.columns:
        out = out.merge(pred, on="model", how="left", suffixes=("_meas", "_pred"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} rows={len(out)}")


if __name__ == "__main__":
    main()
