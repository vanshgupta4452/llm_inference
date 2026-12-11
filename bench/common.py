from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import dataclass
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


def detect_env() -> dict[str, Any]:
    gpu = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    cuda = _cmd(["bash", "-lc", "nvcc --version | tail -1"])
    git_commit = _cmd(["git", "rev-parse", "HEAD"])
    return {
        "gpu": gpu,
        "driver": gpu.split(",")[1].strip() if gpu and "," in gpu else None,
        "cuda": cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit,
    }


def _normalize_engine_info(base_url: str, raw: dict[str, Any]) -> dict[str, Any]:
    norm: dict[str, Any] = {"base_url": base_url, "engine_version": None, "served_model": None}
    v = raw.get("/version")
    if isinstance(v, dict):
        text = v.get("text")
        if isinstance(text, str) and text.strip():
            norm["engine_version"] = text.strip()[:200]
        if isinstance(v.get("version"), str):
            norm["engine_version"] = v["version"]
    models = raw.get("/v1/models")
    if isinstance(models, dict):
        # raw stores status/text; try parse text
        text = models.get("text")
        if isinstance(text, str):
            try:
                obj = json.loads(text)
                data = obj.get("data", []) if isinstance(obj, dict) else []
                if data and isinstance(data[0], dict):
                    norm["served_model"] = data[0].get("id")
                    norm.setdefault("model_info", data[0])
            except Exception:
                pass
    for key in ["/get_model_info", "/get_server_info", "/server_info"]:
        val = raw.get(key)
        if isinstance(val, dict):
            norm[key.lstrip("/")] = val
            for k in ["version", "engine_version", "vllm_version", "sglang_version"]:
                if val.get(k):
                    norm["engine_version"] = str(val.get(k))
    return norm


def detect_engine(base_url: str, timeout: int = 10) -> dict[str, Any]:
    raw: dict[str, Any] = {"base_url": base_url}
    for path in ["/version", "/v1/models", "/health", "/metrics"]:
        try:
            r = requests.get(base_url.rstrip("/") + path, timeout=timeout)
            raw[path] = {"status": r.status_code, "text": r.text[:2000]}
        except Exception as e:
            raw[path] = {"error": str(e)}
    for path in ["/get_model_info", "/get_server_info", "/server_info"]:
        try:
            r = requests.get(base_url.rstrip("/") + path, timeout=timeout)
            if r.ok:
                try:
                    raw[path] = r.json()
                except Exception:
                    raw[path] = {"status": r.status_code, "text": r.text[:2000]}
        except Exception:
            pass
    out = _normalize_engine_info(base_url, raw)
    out["raw"] = raw
    return out


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, default=str))


def post_chat(base_url: str, model: str, prompt: str, max_tokens: int, stream: bool = False, timeout: int = 600,
              extra: dict[str, Any] | None = None, temperature: float = 0.0):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if extra:
        payload.update(extra)
    return requests.post(url, json=payload, stream=stream, timeout=timeout)


def _extract_usage(obj: dict[str, Any]) -> dict[str, Any] | None:
    usage = obj.get("usage")
    if isinstance(usage, dict):
        return usage
    return None


def stream_chat_metrics(base_url: str, model: str, prompt: str, max_tokens: int, timeout: int = 600,
                        extra: dict[str, Any] | None = None, temperature: float = 0.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = post_chat(base_url, model, prompt, max_tokens=max_tokens, stream=True, timeout=timeout, extra=extra, temperature=temperature)
    r.raise_for_status()
    ttft = None
    chunk_times: list[float] = []
    text_parts: list[str] = []
    usage = None
    finish_reason = None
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
        u = _extract_usage(obj)
        if u:
            usage = u
        choices = obj.get("choices", []) or []
        if choices:
            choice = choices[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = (choice.get("delta") or {}).get("content")
            if delta:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                chunk_times.append(now)
                text_parts.append(delta)
    t1 = time.perf_counter()
    itls = [chunk_times[i] - chunk_times[i - 1] for i in range(1, len(chunk_times))]
    out = {
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "output_text": "".join(text_parts),
        "output_chunks": len(chunk_times),
        "chunk_itls_s": itls,
        "chunk_itl_mean_s": sum(itls) / len(itls) if itls else None,
        "finish_reason": finish_reason,
        "usage": usage,
        "itl_method": "chunk_timestamps_proxy",
    }
    if usage:
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        out["prompt_tokens_server"] = pt
        out["completion_tokens_server"] = ct
        if ttft is not None and ct:
            decode_s = max(t1 - t0 - ttft, 0.0)
            out["decode_tps_approx"] = ct / decode_s if decode_s > 0 else None
            out["decode_itl_s_approx"] = decode_s / ct if ct > 0 else None
            out["itl_approx_method"] = "total_decode_time/completion_tokens"
    return out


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


def summarize_numeric(samples: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [float(s[key]) for s in samples if s.get(key) is not None]
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals) if vals else None,
        "p50": percentile(vals, 50),
        "p99": percentile(vals, 99),
        "min": min(vals) if vals else None,
        "max": max(vals) if vals else None,
    }


def load_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "transformers is required for token-accurate prompt generation. Install requirements-gpu.txt or pip install transformers"
        ) from e
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return tok


def build_prompt_to_token_count(tokenizer, target_tokens: int, seed: int) -> tuple[str, int]:
    import random
    rnd = random.Random(seed)
    vocab_size = len(tokenizer)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    candidates = [i for i in range(vocab_size) if i not in special] or list(range(vocab_size))
    ids = [candidates[rnd.randrange(len(candidates))] for _ in range(max(8, target_tokens + 8))]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    enc = tokenizer.encode(text, add_special_tokens=False)
    while len(enc) < target_tokens:
        extra = [candidates[rnd.randrange(len(candidates))] for _ in range(target_tokens - len(enc) + 8)]
        text = text + " " + tokenizer.decode(extra, skip_special_tokens=True)
        enc = tokenizer.encode(text, add_special_tokens=False)
    enc = enc[:target_tokens]
    prompt = tokenizer.decode(enc, skip_special_tokens=True)
    actual = len(tokenizer.encode(prompt, add_special_tokens=False))
    # Actual can differ after decode/encode roundtrip; caller must check server-reported prompt_tokens.
    return prompt, actual
