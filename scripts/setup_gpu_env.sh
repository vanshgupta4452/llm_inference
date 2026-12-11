#!/usr/bin/env bash
set -euo pipefail
# Reproducible GPU env setup for H100 benchmark runs.
# Usage: bash scripts/setup_gpu_env.sh <session_dir> [--install-python-dev]
SESSION_DIR="${1:?usage: setup_gpu_env.sh <session_dir> [--install-python-dev]}"
INSTALL_PYDEV="${2:-}"
mkdir -p "$SESSION_DIR"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
log "session_dir=$SESSION_DIR"

if [[ "$INSTALL_PYDEV" == "--install-python-dev" ]]; then
  log "installing python3-dev/build deps (sudo)"
  sudo apt-get update -y
  sudo apt-get install -y python3-dev python3-venv build-essential
fi

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-gpu.txt

# FlashInfer kernels (best-effort; record outcome)
set +e
python -m pip show flashinfer-python >/dev/null 2>&1 && python - <<'PY' > "$SESSION_DIR/flashinfer_check.txt" 2>&1
import importlib, pkgutil
try:
    import flashinfer
    print('flashinfer', getattr(flashinfer,'__version__','unknown'))
except Exception as e:
    print('flashinfer import failed:', e)
PY
FI_RC=$?
set -e
log "flashinfer_check_rc=$FI_RC"

# Small compile/import check to catch missing Python.h / Triton toolchain issues.
python - <<'PY' > "$SESSION_DIR/python_compile_check.txt" 2>&1
import sysconfig, pathlib, subprocess, sys, os
h = pathlib.Path(sysconfig.get_paths()['include']) / 'Python.h'
print('Python.h exists:', h.exists(), str(h))
# torch/triton import smoke
try:
    import torch
    print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cuda_available', torch.cuda.is_available())
except Exception as e:
    print('torch import failed:', e)
PY

{
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname)"
  echo "pwd=$(pwd)"
  echo "python=$(python --version 2>&1)"
  echo "pip=$(pip --version 2>&1)"
  echo "git_commit=$(git rev-parse HEAD 2>&1 || true)"
} > "$SESSION_DIR/env_versions.txt"
python -m pip freeze > "$SESSION_DIR/pip_freeze.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv,noheader > "$SESSION_DIR/gpu_identity.txt" 2>&1 || true
nvidia-smi -q -d MEMORY,POWER > "$SESSION_DIR/nvidia_smi_q.txt" 2>&1 || true
log "setup complete"
