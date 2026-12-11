# Cost Log

| Date (UTC) | Provider | GPU SKU | Start | Stop | Hours | $/hr | Spend | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-11-25 | Brev | H100 PCIe 80GB | 12:53 | 13:18 (UTC) | ~0.42h | TBD (set $/hr) | TBD | session_20261125T125305Z; vLLM 0.11.0+torch2.8 cu128; 0.5B smoke (fixed prefill max-len 4096, targets 512/1024/1536). Artifacts+tarball downloaded to /tmp/session_20261125T125305Z/. Stop/terminate instance after this. |
| 2026-11-25 | Brev | H100 80GB (SXM evidence; confirm via nvidia-smi -q) | 13:55:30 UTC (gpu monitor first sample) | 14:13:52 UTC (gpu monitor last sample) | ~0.31h monitor window (billing actual TBD) | TBD (recover from provider) | TBD | session_20261125T142000Z (folder name != actual start); vLLM 0.34.0; Qwen/Qwen2.5-7B-Instruct; prefill+decode only; 1st startup failed (Triton/Python.h) then retry succeeded. Raw artifacts local under `results/raw/session_20261125T142000Z/`; tarball `/home/vansh/llm_results/session_20261125T142000Z_8b.tar.gz`. Do not guess spend. |
