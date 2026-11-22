# GPU Run Plan (H100, time-boxed)

## 0) Before instance start (you provide)
- SSH command/key/user, provider, GPU SKU (SXM/PCIe), $/hr, persistent disk path, HF token (if gated).
- Choose baseline model now: prefer ungated equivalent; if using gated Llama, confirm HF access. Use same model/tokenizer for vLLM vs SGLang comparison.
- Priority: `smoke-only` or `8b-baseline` or `baseline+extras`.

## 1) Connect + local pre-clone capture (0-5 min)
```bash
TS=$(date -u +%Y%m%dT%H%M%SZ)
SESSION=session_$TS
LOCAL=/tmp/$SESSION && mkdir -p $LOCAL
ssh <host> "date -u; nvidia-smi; nvcc --version || true; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; uname -a; df -h" | tee $LOCAL/env.txt
```
Start `COST_LOG.md` entry (provider, SKU, $/hr, start UTC). Do not leave instance idle.

## 2) Clone/setup on persistent disk (5-15 min)
```bash
ssh <host> 'set -e
DISK=/persistent   # confirm actual path
REPO=$DISK/llm_inference_run
SESSION=session_<TS>
mkdir -p $REPO/results/raw/$SESSION
[ -d $REPO/.git ] || git clone git@github.com:vanshgupta4452/llm_inference.git $REPO
cd $REPO && git pull --ff-only && git rev-parse HEAD > results/raw/$SESSION/git_commit.txt
python3 -m venv $DISK/.venv-vllm
source $DISK/.venv-vllm/bin/activate
pip install -U pip
pip install -r requirements-gpu.txt
pip install vllm  # pin/version as needed; record actual
export HF_HOME=$DISK/hf PYTHONPATH=$REPO
pip freeze > results/raw/$SESSION/pip_freeze_vllm.txt
python -c "import torch,vllm; print(torch.__version__, torch.version.cuda, vllm.__version__)" | tee results/raw/$SESSION/runtime_versions.txt
'
```
For SGLang comparison, create separate `$DISK/.venv-sglang` and install `sglang[all]` per current docs. Never mix engine envs.

## 3) Mandatory tiny smoke (15-25 min) - Go/No-Go
Model: `Qwen/Qwen2.5-0.5B-Instruct` (ungated). Record exact server cmd.

```bash
# terminal A (server)
source $DISK/.venv-vllm/bin/activate; export HF_HOME=$DISK/hf
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 8000 --max-model-len 2048 --dtype auto 2>&1 | tee $REPO/results/raw/$SESSION/server_smoke.log
# terminal B
export PYTHONPATH=$REPO HF_HOME=$DISK/hf; source $DISK/.venv-vllm/bin/activate
PYTHONPATH=. python scripts/capture_server_info.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-0.5B-Instruct --engine vllm --server-cmd "<exact cmd>" --output-dir results/raw/$SESSION
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model Qwen/Qwen2.5-0.5B-Instruct --smoke --dry-run --server-cmd "<exact cmd>" --output-dir results/raw/$SESSION
PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model Qwen/Qwen2.5-0.5B-Instruct --smoke --server-cmd "<exact cmd>" --output-dir results/raw/$SESSION
```

**Go/No-Go (inspect per-request records in JSON)**:
- Dry-run wrote JSON and made no server calls.
- `env`, `engine_info.engine_version` (or raw probe), `server_cmd`, `flags`, git commit present.
- `prompt_tokens_server` present. Accept mismatch vs target if `abs(mismatch) <= 64` or `<=5%` and explained by chat template; otherwise stop and fix prompt builder.
- `completion_tokens_server` present. If usage missing, record and do not trust TPS/ITL metrics.
- `decode_itl_s_approx` treated as estimate, not true per-token ITL.
- No OOM/server errors. Stop smoke server before next phase.

## 4) 8B baseline (30-60 min, budgeted)
Run only after Go/No-Go pass. Model: chosen 8B (record HF revision/config).

Order (drop from bottom if low on time):
1. **Prefill TTFT** (priority): lengths `512,1024,2048,4096,8192,16000,20000`, repeats 3, `--max-tokens 1`. Time cap 20 min. If slow/OOM, drop 20k/16k first.
2. **Decode sweep** (priority): contexts `1024,8192,20000`, batches `1,2,4,8,16`, max_tokens 128, repeats 2. Time cap 20 min. Drop batch 16/32, then 20k context.
3. **KV/prefix/load quick checks**: only if >=20 min left; use bounded params.

```bash
# server
vllm serve <8B_MODEL> --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto --kv-cache-dtype auto --enable-prefix-caching --enable-chunked-prefill 2>&1 | tee $REPO/results/raw/$SESSION/server_8b.log
# capture
PYTHONPATH=. python scripts/capture_server_info.py --base-url http://127.0.0.1:8000 --model <8B_MODEL> --engine vllm --server-cmd "<exact>" --output-dir results/raw/$SESSION
# prefill
PYTHONPATH=. python bench/prefill_sweep.py --base-url http://127.0.0.1:8000 --model <8B_MODEL> --tokenizer <8B_MODEL> --engine vllm --model-config models/llama-3.1-8b.json --peak-tflops 989 --lengths 512,1024,2048,4096,8192,16000,20000 --repeats 3 --max-tokens 1 --server-cmd "<exact>" --output-dir results/raw/$SESSION
# decode
PYTHONPATH=. python bench/decode_sweep.py --base-url http://127.0.0.1:8000 --model <8B_MODEL> --tokenizer <8B_MODEL> --engine vllm --contexts 1024,8192,20000 --batches 1,2,4,8,16 --max-tokens 128 --repeats 2 --server-cmd "<exact>" --output-dir results/raw/$SESSION
```

## 5) Optional extras (only with remaining budget)
- **SGLang comparison**: separate venv, same model/dtype/context/memory/request params; record effective settings matrix. Only compare after parity confirmed.
- **MoE/MLA**: Qwen3-30B-A3B, DeepSeek-V2-Lite; conservative batches/lengths.
- **Prefix/chunked/load/KV/quant**: use `bench/prefix_cache.py`, `chunked_prefill.py`, `kv_capacity.py`, `load_test.py`, `quant_compare.py`; toggle server flags and record each server cmd. Quality checks manual.
- All marked optional; skip if budget low.

## 6) Data/logging during run
- Raw outputs only under `results/raw/$SESSION/`; never edit old raw files.
- Save server logs (`tee`), GPU monitor: `python scripts/gpu_monitor.py --out results/raw/$SESSION/gpu.csv --interval 1`.
- After each sweep: quick sanity check errors, prompt_tokens_server, usage presence, TTFT outliers.
- Record model revision, tokenizer revision, dtype, max_model_len/context, cache/chunk flags, engine package versions.

## 7) Wrap-up/export before stop (mandatory, 5 min)
```bash
PYTHONPATH=. python analysis/analyze.py --raw-dir results/raw/$SESSION --out results/raw/$SESSION/summary.csv
PYTHONPATH=. python analysis/plots.py --raw-dir results/raw/$SESSION --out-dir results/raw/$SESSION/plots
PYTHONPATH=. python analysis/pred_vs_measured.py --summary results/raw/$SESSION/summary.csv --out results/raw/$SESSION/pred_vs_measured.csv
tar czf $DISK/session_$TS.tar.gz results/raw/$SESSION COST_LOG.md
# scp tarball off-instance before stop/pause
```
Update `COST_LOG.md` stop UTC/spend. Confirm tarball copied to durable local storage. Then stop/pause instance.

## 8) Abort/resume rules
- Abort on repeated OOM, wrong model, missing usage, unexplained prompt mismatch, or engine crash loop.
- Resume = new `SESSION` dir; reuse persistent `HF_HOME`, venvs, repo. Do not overwrite prior session.
- Never run 32k/large batches before 20k smoke/baseline check passes.

## 9) What I need from you
SSH command + key/user, provider/SKU/$/hr, persistent disk path, HF token if gated, chosen model, and priority (`smoke-only`/`8b-baseline`/`baseline+extras`).
