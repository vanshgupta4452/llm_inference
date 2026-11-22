#!/usr/bin/env python3
from __future__ import annotations
import argparse
from bench.common import detect_engine, detect_env, now_iso, write_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--server-cmd", default=None)
    p.add_argument("--output-dir", default="results/raw")
    args = p.parse_args()
    out = {"experiment":"server_info","timestamp_utc":now_iso(),"model":args.model,"engine":args.engine,"server_cmd":args.server_cmd,"env":detect_env(),"engine_info":detect_engine(args.base_url)}
    name = f"server_info_{args.engine}_{args.model.replace('/','_')}_{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{name}", out)
    print(name)

if __name__ == "__main__":
    main()
