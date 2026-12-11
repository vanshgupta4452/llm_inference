# GPU Deploy Run Log (branch: gpu-deploy)

This log records every step taken on local machine and GPU during the remaining execution. All claims must be backed by files under `results/` or command outputs referenced here.

## 2026-12-11 (local) - Session start / baseline

- Local repo: `/home/vansh/llm_inference/repo`, branch created: `gpu-deploy` from `main` (`dd74ed2`).
- Existing uncommitted work carried into branch: updated `COST_LOG.md`, `report/REPORT.md`, `results/predictions.csv`; added `GPU_RUN_PLAN_NEXT.md`, `models/qwen2.5-7b.json`, `report/H100_SESSION_20261125_ANALYSIS.md`.
- Existing measured artifacts (local, untracked by git due results/raw ignore): `results/raw/session_20261125T142000Z/` (prefill/decode/server/gpu csv/summary/plots). External tarball: `/home/vansh/llm_results/session_20261125T142000Z_8b.tar.gz`.
- GPU access check (Brev): `brev exec lesser-beige-puffin ...` **CONNECTED**.
  - Host: `brev-a2g64ibltv` (user `shadeform`)
  - GPU (nvidia-smi): `NVIDIA H100 PCIe, 81559 MiB, driver 570.195.03`
  - Power/memory (nvidia-smi -q): 81559 MiB total, 0 MiB used at check, power limit 350W (min 200 / max 350 / default 310), idle ~50.5W
  - CUDA (nvidia-smi): 12.8; `nvcc` not on PATH
  - Python: 3.10.12; disk: `/dev/vda1 97G total, 21G used, 77G avail`
  - No `/workspace`; no existing `~/llm_inference` repo on GPU.
- Safety note: per AGENTS.md, no long GPU jobs without asking; test on 0.5B first; add `--dry-run` before real runs.

## Planned next steps
1. Push baseline docs/code state to `gpu-deploy`.
2. Clone repo on GPU, create Python venv, install pinned deps (include python-dev fix / FlashInfer note), record exact env.
3. Run local (CPU) validation (`pytest calc/tests`) and regenerate/extend analysis where safe (no raw edits).
4. Run bounded GPU smoke on 0.5B (dry-run then real) and capture artifacts.
5. Run controlled 7B baseline only after smoke gates pass and with bounded scope; document every command/result.

## 2026-12-11 (local) - validation + repo prep

- `PYTHONPATH=. pytest calc/tests -q` => `7 passed in 0.01s`.
- Created `scripts/setup_gpu_env.sh` (venv + requirements install + flashinfer/python.h compile check + env capture) for reproducible GPU setup.
- GPU inspected via Brev exec (no jobs started): H100 PCIe 81559 MiB, driver 570.195.03, CUDA 12.8, power limit 350W, idle ~50W, Python 3.10.12, git 2.34.1, nvcc not on PATH, no existing repo on GPU.
- Branch `gpu-deploy` pushed to origin with baseline docs/config (`69d9269`).

## 2026-12-11 (GPU) - repo sync/setup (no benchmark jobs)

## 2026-12-11 (GPU) - safe prep (no model/GPU jobs)

- Cloned repo to `~/llm_inference` on GPU host (HTTPS; SSH key not configured on GPU). Checked out `gpu-deploy` @ `cefdf39` then pulled to latest.
- Confirmed sudo available (needed for python3-dev install if missing).
- Created session dir: `~/llm_inference/results/raw/session_20261211_gpu_deploy/` (for this deploy session logs; no raw benchmark data yet).
- Next: capture env + run pytest + dry-run sweep on GPU; then ASK before starting any real vLLM model server (GPU job/cost).

## 2026-12-11 (local) - code fixes (prep for next measured run)

Planned/implemented before any new GPU model run:
- `scripts/setup_gpu_env.sh` added (python-dev/venv/deps/flashinfer check/compile check/env capture).
- (pending in this pass) bench measurement controls: warmup, ignore_eos/min_tokens, deterministic sampling flag exposure, decode unique seeds, gpu_monitor append, pred_vs_measured join improvements.

Note: No real vLLM/SGLang server started on GPU in this session so far; only repo clone + pytest check.

Commands/results (GPU, via `brev exec lesser-beige-puffin`):
- `git clone https://github.com/vanshgupta4452/llm_inference.git ~/llm_inference` (HTTPS; SSH host key unavailable on GPU) — OK.
- `git checkout gpu-deploy && git pull --ff-only` — HEAD `10003a1` then `b488ae5` after local push.
- Env capture:
  - `nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv,noheader` => `NVIDIA H100 PCIe, 81559 MiB, 570.195.03, 350.00 W`
  - `nvidia-smi -q -d MEMORY,POWER` => H100 PCIe, 81559 MiB FB total, 0 MiB used at check, power limit/current 350W, idle ~50.5W (saved to `results/raw/session_20261211_gpu_deploy/nvidia_smi_q.txt` on GPU)
  - `python3 --version` => `Python 3.10.12`
  - `nvcc` not on PATH; CUDA 12.8 reported by nvidia-smi
  - `df -h /` => 97G total, 21G used, 77G avail
- `PYTHONPATH=. python3 -m pytest calc/tests -q` on GPU => FAILED (`/usr/bin/python3: No module named pytest`) (pytest not installed in system python). Local machine pytest passed (7 passed).

## Code changes made (this machine, pushed to gpu-deploy)

- `b488ae5` measurement controls: `bench/prefill_sweep.py` + `bench/decode_sweep.py` now support `--warmup`, `--ignore-eos`, `--min-tokens`, `--temperature`; decode uses unique seed per repeat (reduces prefix-cache contamination); `scripts/gpu_monitor.py` supports `--append`.
- `cefdf39` added `scripts/setup_gpu_env.sh` (python-dev/venv/deps/flashinfer check/compile check/env capture).
- `10003a1` updated `SESSION_STATE.md` and `COST_LOG.md` (recorded measured 8B session window/TBD cost; noted gaps).
- `69d9269` added analysis/plan docs and Qwen config/prediction row.

## Remaining (needs user confirmation before GPU spend/jobs)

Per AGENTS: "Do not start long GPU jobs without asking me" and "test on 0.5B model first, add --dry-run".
Safe next steps I can do now without starting model server: install venv/deps on GPU via `scripts/setup_gpu_env.sh`, run dry-run sweep, run pytest in venv.
Needs confirmation before starting real GPU inference:
1. Run 0.5B smoke (real server) on H100 PCIe (`Qwen/Qwen2.5-0.5B-Instruct`, vLLM) — bounded.
2. Run controlled 7B baseline (`Qwen/Qwen2.5-7B-Instruct`) with fixed controls (warmup/ignore_eos/min_tokens/temp/repeats>=5) — longer/costlier.
3. Optional KV/prefix/chunked/load/SGLang experiments per `GPU_RUN_PLAN_NEXT.md`.

## 2026-12-11 (GPU) - env setup (no model server started)

- Ran `bash scripts/setup_gpu_env.sh results/raw/session_20261211_gpu_deploy --install-python-dev` on GPU (venv created, pip upgraded, `requirements.txt` installed). Log: `results/raw/session_20261211_gpu_deploy/setup.log` (on GPU).
- Captured: `env_versions.txt`, `pip_freeze.txt`, `gpu_identity.txt`, `nvidia_smi_q.txt`, `python_compile_check.txt` on GPU.
- Result: Python.h exists (`/usr/include/python3.10/Python.h`); torch/vllm **not installed** (requirements-gpu is engine-agnostic); flashinfer check rc=1 (not installed). pytest in venv: `7 passed`.
- No vLLM/SGLang server started; no model downloaded; no benchmark inference run.

## BLOCKED FOR SAFETY / NEEDS CONFIRMATION

Next action requires starting real GPU inference (costs money). Per AGENTS, test on 0.5B first.
Proposed bounded 0.5B smoke (after confirmation):
1. Install vLLM in venv (`pip install vllm`) — downloads large packages; may use GPU for version check.
2. Start vLLM server: `Qwen/Qwen2.5-0.5B-Instruct` on H100 PCIe (small model) with recorded cmd.
3. Dry-run then real smoke: `scripts/run_sweep.py --engine vllm --model Qwen/Qwen2.5-0.5B-Instruct --smoke --dry-run/real --output-dir results/raw/session_20261211_gpu_deploy/smoke_0_5b`.
4. Capture server info/metrics/logs, stop server, archive.
Awaiting explicit confirmation to proceed with step 1-4.

## 2026-12-11 (GPU) - 0.5B smoke (user confirmed "go")

User confirmation: "go with running .5b modell". Proceeding with bounded 0.5B vLLM smoke on H100 PCIe.
Plan: install vllm in venv, start Qwen/Qwen2.5-0.5B-Instruct server, dry-run then real smoke sweep, capture server info/logs, stop server.

### 0.5B smoke attempt 1 (FAILED - env mismatch)

- Installed `vllm==0.31.0` (pulled `torch==2.13.0+cu130`) in GPU venv. Install completed.
- `python -c "import vllm, torch; ..."` => `vllm 0.31.0, torch 2.13.0+cu130, cuda 13.0, avail True`.
- Started server: `vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.80 --dtype auto --enforce-eager` (background, log `results/raw/session_20261211_gpu_deploy/smoke_0_5b/server.log`).
- Result: **FAILED** before model load. Root cause: `RuntimeError: The NVIDIA driver on your system is too old (found version 12080). Please update your GPU driver...` (torch cu130 incompatible with driver 570.195.03 / CUDA 12.8).
- Action: stop failed process; reinstall torch cu128 + vllm compatible with driver (using known-good pair from prior session: torch 2.8.0 cu128 + vllm 0.11.0) then retry bounded smoke.

### 0.5B smoke attempt 2 (SUCCESS, bounded)

- Driver constraint discovered: installed vllm 0.31.0 pulled torch 2.13.0+cu130; server failed with `NVIDIA driver ... too old (found version 12080)` on driver 570.195.03. Stopped process.
- Fix: created `.venv_vllm_cu128`, installed `torch==2.8.0+cu128` + `vllm==0.11.0` (matching prior successful session), then `transformers==4.57.6` (4.49 incompatible with vllm 0.11.0; 5.x broke Qwen2Tokenizer attribute).
- Server started (enforce-eager): `vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.80 --dtype auto --enforce-eager`. `/health` 200, `/version` = `0.11.0`.
- Server info captured: `results/raw/session_20261211_gpu_deploy/smoke_0_5b/server_info_vllm_Qwen_Qwen2.5-0.5B-Instruct_2026-12-11T08-39-48.397728+00-00.json`.
- Dry-run sweep: pass (`smoke_0_5b/` run_meta + dry-run prefill/decode JSON).
- Real smoke sweep (`smoke_0_5b_real/`): pass.
  - Prefill (2 repeats): len 512 mean TTFT 0.321s, mismatch +29 tokens; len 2048 mean TTFT 0.0366s, mismatch +29 tokens (first 512 included warm/model-load jitter visible; small smoke only).
  - Decode (1 repeat, ctx 1024): batch1 TPS 106.9 ITL~8.19ms; batch2 TPS 212.8 ITL~7.74ms; batch4 TPS 375.0 ITL~8.44ms.
  - `/metrics` showed no preemptions, 0 running/waiting after run. GPU mem ~65GB during serve, 0% util / 0 MiB after stop.
- Bug found/fixed during run: `bench/common.py` missing `temperature` arg used by new measurement controls; fixed (`84f8663`) and pulled on GPU.
- Server stopped; GPU idle confirmed.

Artifacts on GPU: `results/raw/session_20261211_gpu_deploy/{setup.log,env_versions.txt,pip_freeze.txt,gpu_identity.txt,nvidia_smi_q.txt,python_compile_check.txt,torch_cu128_install.log,vllm_0110_install.log,transformers_fix.log,smoke_0_5b/,smoke_0_5b_real/}`.

- Copied smoke artifacts back to local machine: `brev copy lesser-beige-puffin:/tmp/session_20261211_gpu_deploy_smoke05b.tar.gz /tmp/...` then extracted to local `results/raw/session_20261211_gpu_deploy/` (gitignored, not committed). GPU server stopped; GPU verified idle.
- Status: 0.5B smoke complete. Next requires confirmation (cost): controlled 7B baseline on same H100 PCIe using cu128 vllm env + measurement controls (warmup>=2, ignore_eos/min_tokens=128, repeats>=5, unique seeds, metrics scrape, windowed GPU monitor).

## 2026-12-11 - 7B controlled baseline (user: "go ahead dont wory of gpu budget", save results to github model-named branch)

- Created branch `run/qwen2.5-7b-instruct-h100-pcie` for this run.
- Target model: `Qwen/Qwen2.5-7B-Instruct` (pinned HF ID). GPU: Brev H100 PCIe 80GB (driver 570.195.03, CUDA 12.8, 350W).
- Engine: vLLM 0.11.0 + torch 2.8.0+cu128 (cu130 incompatible with driver). Python 3.10 venv `.venv_vllm_cu128`.
- Will record server cmd/flags/env/git commit/metrics; dry-run before real; warmup+ignore_eos+min_tokens+temp0+unique seeds.

## 2026-12-11 - 7B baseline results (H100 PCIe)

- Model: Qwen/Qwen2.5-7B-Instruct, vLLM 0.11.0, torch 2.8.0+cu128, driver 570.195.03, H100 PCIe 81559MiB 350W.
- Server: `vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype auto --enable-chunked-prefill --enforce-eager`
- Prefill (warmup=2, repeats=5, max_tokens=1, peak_tflops=756 PCIe): 512->38.1ms/MFU0.292, 1024->53.0ms/0.406, 2048->90.3ms/0.476, 4096->170.2ms/0.515, 8192->362.3ms/0.507, 16000->752.3ms/0.520, 20000->1008.1ms/0.506. Prompt mismatch +29 tokens (chat template) consistent.
- Decode (warmup=2, repeats=5, max_tokens=128, ignore_eos+min_tokens=128, temp=0): ctx1024 b1/2/4/8/16 => 89.6/179.8/349.3/667.6/1225.9 tok/s (ITL 10.9-11.8ms); ctx8192 => 87.7/171.4/325.6/595.9/1008.5 tok/s (11.0-14.0ms); ctx16384 => 55.8/162.8/301.5/517.4/820.0 tok/s (11.3-16.2ms). All completions 128 tokens.
- Metrics snapshot: no preemptions observed (`vllm:num_preemptions_total` 0.0). GPU monitor CSV not captured (pynvml missing in vllm venv).
- Server stopped; GPU idle verified (0 MiB). Artifacts saved under `results/raw/session_20261211_7b_h100_pcie/` and force-added to git on model-named branch per user request.

## 2026-12-11 - Optimization pass (user requested: optimize both models, reduce response time)

Plan:
- 0.5B (Qwen/Qwen2.5-0.5B-Instruct): run baseline (enforce-eager) vs optimized (no enforce-eager / cudagraph path, chunked prefill) on same matrix; save artifacts.
- 7B (Qwen/Qwen2.5-7B-Instruct): run optimized (no enforce-eager) vs existing eager baseline; save artifacts.
- Keep same measurement controls (warmup, repeats, ignore_eos/min_tokens, temp0).
- Save results on model-named branches and push.
