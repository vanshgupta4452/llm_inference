from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


@dataclass
class RunMeta:
    model: str
    engine: str
    engine_version: str | None
    gpu: str | None
    driver: str | None
    cuda: str | None
    timestamp_utc: str
    flags: dict[str, Any]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cmd(cmd: list[str]) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        return None


def detect_env() -> dict[str, str | None]:
    gpu = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    cuda = _cmd(["bash", "-lc", "nvcc --version | tail -1"])
    return {
        "gpu": gpu,
        "driver": gpu.split(",")[1].strip() if gpu and "," in gpu else None,
        "cuda": cuda,
        "python": platform.python_version(),
    }


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, default=str))


def post_chat(base_url: str, model: str, prompt: str, max_tokens: int, stream: bool = False, timeout: int = 600):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    return requests.post(url, json=payload, stream=stream, timeout=timeout)


def stream_ttft_itl(base_url: str, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = post_chat(base_url, model, prompt, max_tokens=max_tokens, stream=True)
    r.raise_for_status()
    ttft = None
    token_times = []
    text = []
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
        if delta:
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            token_times.append(now)
            text.append(delta)
    t1 = time.perf_counter()
    itls = [token_times[i] - token_times[i - 1] for i in range(1, len(token_times))]
    return {
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "output_tokens_approx": len(token_times),
        "itls_s": itls,
        "itl_mean_s": sum(itls) / len(itls) if itls else None,
        "text_len": sum(len(t) for t in text),
    }


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] * (c - k) + s[c] * (k - f)
