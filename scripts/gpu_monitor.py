#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="NVML GPU monitor")
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=None, help="Seconds; default runs until Ctrl-C")
    p.add_argument("--append", action="store_true", help="Append rows to existing CSV instead of overwriting")
    args = p.parse_args()

    try:
        import pynvml
    except Exception as e:
        raise SystemExit(f"pynvml required: {e}")

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(name, bytes):
        name = name.decode()
    fields = [
        "ts_utc", "gpu_name", "power_w", "sm_clock_mhz", "mem_clock_mhz",
        "gpu_util_pct", "mem_util_pct", "mem_used_mb", "mem_total_mb", "temp_c",
    ]
    t0 = time.time()
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append and outp.exists() else "w"
    with open(outp, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if mode == "w":
            w.writeheader()
        try:
            while True:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                row = {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "gpu_name": name,
                    "power_w": pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                    "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
                    "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
                    "gpu_util_pct": util.gpu,
                    "mem_util_pct": util.memory,
                    "mem_used_mb": mem.used / 1e6,
                    "mem_total_mb": mem.total / 1e6,
                    "temp_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
                }
                w.writerow(row)
                f.flush()
                if args.duration and (time.time() - t0) >= args.duration:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
