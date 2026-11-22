# GPU Run Plan (H100, time-boxed)

## 0) Before you start instance
- Have ready: SSH command, provider, GPU SKU (SXM/PCIe), $/hr, persistent disk path, HF token if needed.
- Start instance only when ready to run commands continuously. Pause/stop when idle.
- I will only start after you give SSH command.

## 1) Connect and record environment (first 5 min)
```bash
# you provide: ssh <user@host> ...
date -u
nvidia-smi
nvcc --version || true
python3 --version
uname -a
df -h
```
Record to `results/raw/session_<ts>/env.txt` and `COST_LOG.md` start time. Capture GPU name, driver, VRAM, CUDA, provider rate.

## 2) Clone and setup (5-10 min)
```bash
git clone git@github.com:vanshgupta4452/llm_inference.git ~/llm_inference_run
cd ~/llm_inference_run
git rev-parse HEAD | tee results/raw/session_<ts>/git_commit.txt
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements-gpu.txt
# engine envs separate to avoid conflicts:
# python3 -m venv .venv-vllm && source .venv-vllm/bin/activate && pip install -r requirements-gpu.txt vllm
# python3 -m venv .venv-sglang && source .venv-sglang/bin/activate && pip install -r requirements-gpu.txt "sglang[all]"
export HF_HOME=/persistent/hf  # use persistent disk
export PYTHONPATH=$PWD
```
Record package versions: `pip freeze > results/raw/session_<ts>/pip_freeze.txt`.

## 3) Tiny-model smoke (mandatory, 10-15 min)
Use small ungated model first (e.g. `Qwen/Qwen2.5-0.5B-Instruct`).
```bash
# terminal A: start server, record exact command
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 8000 --max-model-len 2048 --dtype auto
# terminal B
PYTHONPATH=. python scripts/capture_server_info.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-0.5B-Instruct --engine vllm --server-cmd "..." --output-dir results/raw/session_<ts>
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model Qwen/Qwen2.5-0.5B-Instruct --smoke --dry-run --server-cmd "..." --output-dir results/raw/session_<ts>
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model Qwen/Qwen2.5-0.5B-Instruct --smoke --server-cmd "..." --output-dir results/raw/session_<ts>
```
**Go/No-Go checks before paid long run**:
- JSON has `env`, `engine_info.engine_version`, `server_cmd`, `flags`.
- `prompt_tokens_server` present and mismatch small/explained.
- `completion_tokens_server` present; `decode_itl_s_approx` treated as estimate only.
- No OOM/errors. Stop server after smoke.

## 4) Baseline 8B run (30-45 min)
Model: `meta-llama/Llama-3.1-8B-Instruct` or ungated equivalent (verify config.json).
```bash
# start vLLM with recorded flags
vllm serve <model> --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto --kv-cache-dtype auto --enable-prefix-caching --enable-chunked-prefill
# capture info
PYTHONPATH=. python scripts/capture_server_info.py ... --server-cmd "..." --output-dir results/raw/session_<ts>
# bounded sweeps
PYTHONPATH=. python bench/prefill_sweep.py --base-url http://127.0.0.1:8000 --model <model> --tokenizer <model> --engine vllm --model-config models/llama-3.1-8b.json --peak-tflops 989 --lengths 512,1024,2048,4096,8192,16000,20000 --repeats 5 --max-tokens 1 --server-cmd "..." --output-dir results/raw/session_<ts>
PYTHONPATH=. python bench/decode_sweep.py  --base-url http://127.0.0.1:8000 --model <model> --tokenizer <model> --engine vllm --contexts 1024,8192,20000 --batches 1,2,4,8,16,32 --max-tokens 128 --repeats 3 --server-cmd "..." --output-dir results/raw/session_<ts>
```
If 20k causes OOM/slowdown, reduce max length/batch and record.

## 5) Optional extended runs (only if time/budget remains)
- **MoE/MLA**: Qwen3-30B-A3B, DeepSeek-V2-Lite with same harness; adjust lengths/batches conservatively.
- **SGLang comparison**: restart in `.venv-sglang`, same model/settings where possible, record exact cmd; run same prefill/decode/prefix tests.
- **Prefix/chunked/load/KV**: toggle server flags, run `bench/prefix_cache.py`, `bench/chunked_prefill.py`, `bench/kv_capacity.py`, `bench/load_test.py` with bounded params.
- **Quantization**: separate server run (FP8/AWQ), same sweep, record quality caveat.

## 6) Data handling during run
- All outputs go to `results/raw/session_<ts>/`; never edit existing raw files.
- Monitor GPU/power: `python scripts/gpu_monitor.py --out results/raw/session_<ts>/gpu.csv --interval 1` in background.
- Save server logs: `... 2>&1 | tee results/raw/session_<ts>/server_vllm.log`.
- After each major run: quick sanity check prompt_tokens_server, errors, TTFT outliers.

## 7) Wrap-up before instance stop (5 min)
```bash
PYTHONPATH=. python analysis/analyze.py --raw-dir results/raw/session_<ts> --out results/raw/session_<ts>/summary.csv
PYTHONPATH=. python analysis/plots.py --raw-dir results/raw/session_<ts> --out-dir results/raw/session_<ts>/plots
tar czf session_<ts>.tar.gz results/raw/session_<ts> COST_LOG.md
# scp tarball/local git push results metadata if desired
```
Update `COST_LOG.md` stop time/spend. Stop/pause instance.

## 8) Abort rules
- Stop immediately on repeated OOM, wrong model loaded, missing usage fields, or prompt-token mismatch > small threshold unexplained.
- Do not run 32k/large batches until 20k/8B smoke passes.
- Never leave instance idle.

## 9) What I need from you to start
1. SSH command (and key/user details if needed).
2. Confirm provider, $/hr, persistent disk path, HF token if gated model.
3. Priority: "smoke only" or "8B baseline + extras if time".
